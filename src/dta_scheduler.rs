use crate::sync::atomic::{AtomicU8, AtomicU32, AtomicUsize, Ordering};
use alloc::vec::Vec;
#[allow(unused_imports)]
use core::arch::asm;
use core::cell::UnsafeCell;
use core::mem::MaybeUninit;

/// Task Index used for Zero-Copy passing within the `ContextPool`.
pub type TaskIndex = u32;

/// Number of tasks in a single `TaskChunk`.
pub const CHUNK_SIZE: usize = 32;

/// Capacity of a single core-to-core mailbox.
/// MUST be a power of two for bitwise masking.
pub const MAILBOX_CAPACITY: usize = 65_536;

/// Mask for mailbox index wrap-around.
pub const MAILBOX_MASK: usize = MAILBOX_CAPACITY - 1;

/// Capacity of a worker's local execution queue.
/// Sized to exactly hold the max queue without global locks.
pub const LOCAL_QUEUE_CAPACITY: usize = 131_072;

/// Mask for local queue index wrap-around.
pub const LOCAL_QUEUE_MASK: usize = LOCAL_QUEUE_CAPACITY - 1;
/// High-water mark above which a worker stops accepting new chunks and routes
/// them onward. Set at 7/8 capacity so `push_batch` has guaranteed headroom for
/// one full chunk on top.
pub const LOCAL_QUEUE_HIGH_WATERMARK: usize = LOCAL_QUEUE_CAPACITY - LOCAL_QUEUE_CAPACITY / 8;

/// How many same-core enqueues [`Worker::push_local`] accepts before
/// refreshing `load_level`.
///
/// Must be a power of two (checked via `trailing_zeros`, matching the
/// style of [`Worker::tick`]'s periodic threshold adjustment).
///
/// Without this, `load_level` — and therefore `enqueue_deflect`'s
/// stay-local-vs-deflect decision — is only ever refreshed *between* full
/// drains of a worker's local queue (inside `poll_mailboxes`, called after
/// `Worker::dispatch_loop` returns). Two related patterns both defeat that:
/// a fiber that spawns many children in one synchronous burst (a single
/// `push_local` storm from one `switch_fn` call, which `dispatch_loop`'s
/// outer loop never gets to observe mid-storm), and a recursive fan-out
/// where each child is its own separately-dispatched fiber that itself
/// spawns more children before ever yielding (many small `dispatch_loop`
/// iterations, none of which return to the outer scheduler loop until the
/// whole subtree drains). Either way — still a Bag-of-Tasks in the sense of
/// having no inter-task dependencies, just arriving as one internal burst
/// rather than a temporally-spread external one — the *entire* burst can
/// run to completion on a single worker: every `enqueue_deflect` call along
/// the way reads the same pre-burst `load_level`, which never reflects the
/// backlog the burst is itself creating, so it never crosses
/// `deflection_threshold` and nothing ever gets deflected, no matter how
/// large that backlog actually gets. Refreshing inside `push_local` itself
/// — the one choke point both patterns funnel through — catches both.
/// 32 enqueues is frequent enough to catch a growing backlog well before it
/// threatens `LOCAL_QUEUE_CAPACITY`, while being far too infrequent (one
/// extra `local_tail`/`local_head` load, one `store`, every 32 pushes) to
/// show up against the cost of the pushes themselves.
pub const LOAD_REFRESH_PERIOD: u32 = 32;

/// The worker count `Worker::new`'s N-aware load scale is calibrated against.
///
/// At exactly this many total workers, [`Worker::update_load`]'s
/// absolute-backlog signal behaves identically to the crate's original
/// fixed `queue_len >> 13` formula (i.e. "100% load" at `queue_len =
/// 8192`) — the configuration this project's own tests and benchmarks have
/// actually been tuned and validated against. See
/// [`LOAD_SCALE_REFERENCE_SHIFT`] for why: N above this reference gets a
/// *smaller* absolute trigger point (each worker's fair share of a burst
/// shrinks as there are more peers to share it with), N below gets a
/// *larger* one, and N at the reference is untouched.
pub const LOAD_SCALE_REFERENCE_N: usize = 8;

/// The `>>` shift `Worker::update_load` used unconditionally before the
/// N-aware fix — see [`LOAD_SCALE_REFERENCE_N`].
///
/// `u8`: shift amounts for a `usize`/`u64` value never need more than a
/// handful of bits, and [`Worker`] packs this into the same cache line as
/// several other small fields — no reason to spend 4 bytes representing a
/// number that never exceeds [`LOAD_SCALE_SHIFT_MAX`].
pub const LOAD_SCALE_REFERENCE_SHIFT: u8 = 13;

/// Clamp on `Worker::update_load`'s per-worker absolute-backlog shift.
///
/// Keeps pathological worker counts (a single-worker degenerate run, or a
/// hypothetical many-thousand-way deployment) from pushing the "100% load"
/// queue depth to somewhere absurd (respectively: never, or after a
/// literal handful of tasks). `1 << 17` (`LOCAL_QUEUE_CAPACITY`) and `1 <<
/// 4` bound the trigger's absolute queue depth to `[16, 131072]`
/// regardless of `N`.
pub const LOAD_SCALE_SHIFT_MIN: u8 = 4;
/// See [`LOAD_SCALE_SHIFT_MIN`].
pub const LOAD_SCALE_SHIFT_MAX: u8 = 17;

/// EWMA decay rate `Worker::update_load` uses to track a worker's own
/// recent-normal queue depth.
///
/// The standard `ewma += α·(sample − ewma)` update — the same form as
/// TCP's RTT estimator. Smaller values adapt faster (more weight on the
/// newest sample) but track transient spikes more readily as "the new
/// normal"; larger values are slower to adapt but more resistant to being
/// dragged around by a single burst. A plain `f32` constant, computed via
/// [`f32::algebraic_mul`]/[`f32::algebraic_add`]/[`f32::algebraic_sub`] in
/// `update_load` rather than hand-rolled fixed-point integer arithmetic —
/// simpler, and those methods let the compiler reassociate/fuse the
/// expression the way it could for any other floating-point code, without
/// the strict IEEE-754 ordering `+`/`-`/`*` would otherwise force on an
/// already-approximate estimator.
pub const EWMA_ALPHA: f32 = 0.125;

/// Floor under the EWMA baseline used when computing the relative-anomaly
/// signal.
///
/// Without it, a worker with a near-zero recent history (freshly started,
/// or idle for a while — exactly the state a burst typically starts from)
/// would divide by (approximately) zero; instead it reacts to even a
/// modest queue depth as maximally anomalous, which is the correct
/// behaviour for that case: an idle worker suddenly holding *any*
/// meaningful backlog *is* anomalous relative to its own recent history.
pub const EWMA_MIN_BASELINE: f32 = 4.0;

/// How many multiples of a worker's own recent-average queue depth counts
/// as fully anomalous (maps to a 100% relative-load signal).
///
/// E.g. `3` means "queue depth at 3× my own recent normal is as urgent as
/// being at the absolute capacity ceiling."
pub const EWMA_ANOMALY_MULTIPLIER: f32 = 3.0;

/// Warehouse capacity in chunks. 32 768 chunks × 32 tasks = 1 048 576 tasks of
/// emergency back-pressure storage. Must be a power of two for bitwise masking.
pub const WAREHOUSE_CAPACITY: usize = 32_768;

/// Mask for warehouse index wrap-around.
pub const WAREHOUSE_MASK: usize = WAREHOUSE_CAPACITY - 1;

/// Batch Ownership Transfer Chunk.
///
/// A chunk of 32 task indices, transferred in a single atomic pointer exchange
/// to minimize coherency traffic across the P2P mesh.
///
/// `hop_count` tracks how many times this chunk has been re-deflected when the
/// receiving worker's queue was over the high-water mark. Once it exceeds
/// `DtaScheduler::max_hops`, the chunk is funneled into the warehouse instead
/// of bouncing further between cores — this is the bound that prevents the
/// classic "starving fiber held by full mailbox" deadlock.
#[derive(Debug, Clone, Copy)]
#[repr(C)]
pub struct TaskChunk {
    /// Array of task indices in this chunk. (128 bytes)
    pub tasks: [TaskIndex; CHUNK_SIZE],
    /// Number of active tasks in this chunk.
    pub count: u16,
    /// Number of times this chunk has been re-routed. Bounded by `max_hops`.
    pub hop_count: u8,
    /// Priority class of the task(s) in this chunk, packed as
    /// [`crate::api::Priority::level`] in the low two bits.
    ///
    /// This is what keeps the priority contract alive across a mailbox hop:
    /// `route_chunk` runs on the *receiving* worker, which has no other way
    /// to know that the chunk it just popped contains a fiber that must not
    /// be deflected again. Every chunk this scheduler builds holds a single
    /// task (`enqueue_pinned`/`enqueue_deflect` both wrap one index), so one
    /// class covers the whole chunk.
    flags: u8,
    /// Rounds the chunk's stride to 144 B (a multiple of 16, not of the
    /// 64-byte cache line — see below).
    _pad: [u8; 12],
}

// Deliberately NOT cache-line-aligned, despite `Mailbox::buffer` storing a
// raw `[TaskChunk; MAILBOX_CAPACITY]` with no per-slot padding: at 144 B
// (2.25 cache lines), consecutive chunks in that array drift across line
// boundaries rather than each starting fresh, so a producer writing chunk
// `i` and a consumer reading chunk `i-1` can occasionally share a line —
// checked and rejected padding to 192 B (the next 64-byte multiple that
// fits 132 B of real data) because `Mailbox` is one of `N*(N-1)` in a
// full P2P mesh, each `MAILBOX_CAPACITY = 65536` slots deep: the extra
// 48 B/slot is ~3 MB *per mailbox*, which is tens of GB in aggregate at
// the worker counts this crate targets (e.g. N=128 → ~48 GB). Accepted
// instead because `Mailbox` is genuinely SPSC — the occasional line
// shared between the one producer and the one consumer is, at worst, a
// wider read/write than strictly necessary, not the classic multi-writer
// false-sharing invalidation storm the padded structs elsewhere in this
// file (`Worker`, `Warehouse`) exist to prevent.

/// Bits of [`TaskChunk::flags`] holding the packed priority class.
const PRIORITY_FLAGS_MASK: u8 = 0b11;

/// Marks [`TaskChunk::flags`] as carrying a priority at all.
///
/// Needed because `Priority::level()` starts at `0` (`Low`), so an
/// all-zero `flags` byte would otherwise be indistinguishable from "this
/// chunk was built by `Low`-priority code" and a zeroed chunk would read
/// back as `Low` instead of the neutral `Normal`.
const PRIORITY_FLAGS_SET: u8 = 0x80;

impl TaskChunk {
    /// Builds a one-task chunk carrying `task` at `priority`.
    #[inline(always)]
    #[must_use]
    pub fn single(task: TaskIndex, priority: crate::api::Priority) -> Self {
        let mut chunk = Self::default();
        chunk.tasks[0] = task;
        chunk.count = 1;
        chunk.flags = PRIORITY_FLAGS_SET | (priority.level() & PRIORITY_FLAGS_MASK);
        chunk
    }

    /// The priority class this chunk was built with.
    ///
    /// A chunk that never went through [`TaskChunk::single`] — only
    /// `Default::default()`, i.e. not built by this scheduler — reports
    /// `Normal`, so an unmarked chunk is scheduled exactly as it was before
    /// priorities existed.
    #[inline(always)]
    #[must_use]
    pub const fn priority(&self) -> crate::api::Priority {
        if self.flags & PRIORITY_FLAGS_SET == 0 {
            return crate::api::Priority::Normal;
        }
        crate::api::Priority::from_level(self.flags & PRIORITY_FLAGS_MASK)
    }
}

impl Default for TaskChunk {
    #[inline(always)]
    fn default() -> Self {
        Self {
            tasks: [0; CHUNK_SIZE],
            count: 0,
            hop_count: 0,
            flags: 0,
            _pad: [0; 12],
        }
    }
}

/// Helper for Huge Page Allocation to eliminate TLB Misses.
///
/// Manages page-aligned memory regions that utilize 2MB or 1GB huge pages
/// (where supported by the OS) to maximize memory throughput.
#[allow(dead_code)]
pub struct HugeBuffer<T> {
    /// Pointer to the allocated memory.
    ptr: *mut T,
    size_bytes: usize,
    is_mmap: bool,
}

unsafe impl<T> Send for HugeBuffer<T> {}
unsafe impl<T> Sync for HugeBuffer<T> {}

impl<T> HugeBuffer<T> {
    /// Allocates a new `HugeBuffer` using OS-specific huge page primitives.
    #[inline(never)]
    #[must_use]
    #[allow(clippy::useless_let_if_seq)]
    pub fn new() -> Option<Self> {
        let size_bytes = core::mem::size_of::<T>();

        #[cfg(unix)]
        unsafe {
            let base_flags = libc::MAP_PRIVATE | libc::MAP_ANONYMOUS;

            // Tier 1: explicit MAP_HUGETLB for ≥ 2 MiB regions when the kernel
            // has hugepages reserved.  Cheapest TLB footprint when available.
            let mut ptr = libc::MAP_FAILED;
            if size_bytes >= 2 * 1024 * 1024 {
                ptr = libc::mmap(
                    core::ptr::null_mut(),
                    size_bytes,
                    libc::PROT_READ | libc::PROT_WRITE,
                    base_flags | 0x40000, // MAP_HUGETLB
                    -1,
                    0,
                );
            }

            // Tier 2: plain anonymous mmap with MAP_NORESERVE.  Kernel can
            // still back this with transparent huge pages (khugepaged /
            // MADV_HUGEPAGE).  This tier was previously absent — the old
            // code jumped straight from a failed HUGETLB to
            // std::alloc::alloc_zeroed, which on Linux uses glibc's malloc
            // heuristics rather than a clean page-aligned mapping and so
            // cannot get a THP backing.
            //
            // MAP_NORESERVE is critical for the large MAILBOX_CAPACITY:
            // each mailbox reserves ~9 MiB of address space, and an
            // 8-worker runtime asks for ~600 MiB total.  Without
            // NORESERVE, kernels with overcommit_memory=2 (strict
            // accounting — common in containers and on QEMU rootfses)
            // refuse the mapping outright even though the runtime touches
            // only a tiny fraction of each buffer at steady state.  With
            // NORESERVE the virtual mapping always succeeds and physical
            // pages are demand-faulted on first write only.  This is what
            // makes the runtime viable under QEMU-emulated aarch64 CI.
            if ptr == libc::MAP_FAILED {
                // libc::MAP_NORESERVE is defined on every Unix the crate
                // supports (Linux/glibc/musl/android = 0x4000, BSDs = 0x40,
                // OpenBSD = 0x0000/no-op) — the bit never collides with
                // other map flags, so the OR is portable.
                ptr = libc::mmap(
                    core::ptr::null_mut(),
                    size_bytes,
                    libc::PROT_READ | libc::PROT_WRITE,
                    base_flags | libc::MAP_NORESERVE,
                    -1,
                    0,
                );
            }

            if ptr != libc::MAP_FAILED {
                // Anonymous mmap pages are already zero-filled by the kernel
                // (MAP_ANONYMOUS contract).  The previous explicit
                // `write_bytes(ptr, 0, size_bytes)` was a pure 9 MB-class
                // memset per mailbox at init time — for an 8-worker runtime
                // this added ~600 MB of wasted write traffic against caches
                // and the memory bus.  Skip it: rely on the kernel's
                // guarantee.

                // On Linux, hint the kernel that this region wants huge-page
                // backing if standard mapping fell through (Tier 2).  Best-
                // effort: ignore the return value.
                #[cfg(target_os = "linux")]
                {
                    const MADV_HUGEPAGE: libc::c_int = 14;
                    libc::madvise(ptr, size_bytes, MADV_HUGEPAGE);
                }

                return Some(Self {
                    ptr: ptr.cast::<T>(),
                    size_bytes,
                    is_mmap: true,
                });
            }

            // Tier 3: aligned std::alloc fallback for environments where mmap
            // itself is exhausted (rare — QEMU/aarch64, sandboxed containers).
            let layout = std::alloc::Layout::from_size_align(size_bytes, 64).ok()?;
            let alloc_ptr = std::alloc::alloc_zeroed(layout);
            if alloc_ptr.is_null() {
                return None;
            }
            Some(Self {
                ptr: alloc_ptr.cast::<T>(),
                size_bytes,
                is_mmap: false,
            })
        }

        #[cfg(windows)]
        unsafe {
            use windows_sys::Win32::System::Memory;
            #[cfg(feature = "windows-root")]
            {
                let mut ptr = Memory::VirtualAlloc(
                    core::ptr::null_mut(),
                    size_bytes,
                    Memory::MEM_RESERVE | Memory::MEM_COMMIT | Memory::MEM_LARGE_PAGES,
                    Memory::PAGE_READWRITE,
                );
                if ptr.is_null() {
                    ptr = Memory::VirtualAlloc(
                        core::ptr::null_mut(),
                        size_bytes,
                        Memory::MEM_RESERVE | Memory::MEM_COMMIT,
                        Memory::PAGE_READWRITE,
                    );
                    if ptr.is_null() {
                        return None;
                    }
                }
                Some(Self {
                    ptr: ptr.cast::<T>(),
                    size_bytes,
                    is_mmap: false,
                })
            }
            #[cfg(not(feature = "windows-root"))]
            {
                let ptr = Memory::VirtualAlloc(
                    core::ptr::null_mut(),
                    size_bytes,
                    Memory::MEM_RESERVE | Memory::MEM_COMMIT,
                    Memory::PAGE_READWRITE,
                );
                if ptr.is_null() {
                    return None;
                }
                Some(Self {
                    ptr: ptr.cast::<T>(),
                    size_bytes,
                    is_mmap: false,
                })
            }
        }
    }
}

impl<T> Drop for HugeBuffer<T> {
    #[inline(never)]
    fn drop(&mut self) {
        #[cfg(unix)]
        unsafe {
            if self.is_mmap {
                libc::munmap(self.ptr.cast::<libc::c_void>(), self.size_bytes);
            } else {
                let layout = std::alloc::Layout::from_size_align_unchecked(self.size_bytes, 64);
                std::alloc::dealloc(self.ptr.cast::<u8>(), layout);
            }
        }
        #[cfg(windows)]
        unsafe {
            windows_sys::Win32::System::Memory::VirtualFree(
                self.ptr.cast::<core::ffi::c_void>(),
                0,
                windows_sys::Win32::System::Memory::MEM_RELEASE,
            );
        }
    }
}

/// Single-Producer Single-Consumer (SPSC) Queue for the P2P Mesh Mailbox.
///
/// Aligned to 64 bytes to prevent false sharing between sender and receiver cores.
#[repr(C, align(64))]
pub struct Mailbox {
    pub head: AtomicUsize,
    _pad1: [u8; 64 - core::mem::size_of::<AtomicUsize>()],

    pub tail: AtomicUsize,
    _pad2: [u8; 64 - core::mem::size_of::<AtomicUsize>()],

    pub buffer: HugeBuffer<UnsafeCell<[TaskChunk; MAILBOX_CAPACITY]>>,
}

unsafe impl Sync for Mailbox {}
unsafe impl Send for Mailbox {}

impl Mailbox {
    /// Creates a new, empty Mailbox.
    #[inline(never)]
    #[must_use]
    pub fn new() -> Option<Self> {
        Some(Self {
            head: AtomicUsize::new(0),
            _pad1: [0; 56],
            tail: AtomicUsize::new(0),
            _pad2: [0; 56],
            buffer: HugeBuffer::new()?,
        })
    }

    /// Pushes a `TaskChunk` into the mailbox.
    ///
    /// Utilizes hardware-specific demote/clean instructions to accelerate
    /// visibility of the updated tail pointer to the consumer core.
    ///
    /// # Errors
    /// Returns the `TaskChunk` back to the caller if the mailbox is full.
    #[inline(always)]
    #[allow(clippy::result_large_err)]
    pub fn push(&self, chunk: TaskChunk) -> Result<(), TaskChunk> {
        let current_tail = self.tail.load(Ordering::Relaxed);
        let next_tail = (current_tail + 1) & MAILBOX_MASK;

        if next_tail == self.head.load(Ordering::Acquire) {
            return Err(chunk);
        }

        unsafe {
            let buffer_ptr = (*self.buffer.ptr).get().cast::<TaskChunk>();
            *buffer_ptr.add(current_tail) = chunk;
        }

        self.tail.store(next_tail, Ordering::Release);

        #[cfg(all(
            feature = "hw-acceleration",
            any(target_arch = "x86", target_arch = "x86_64")
        ))]
        unsafe {
            core::arch::asm!("cldemote [{}]", in(reg) &raw const self.tail);
        }

        #[cfg(all(feature = "hw-acceleration", target_arch = "aarch64"))]
        unsafe {
            core::arch::asm!("dc cvac, {}", in(reg) &self.tail);
        }

        #[cfg(all(feature = "hw-acceleration", target_arch = "riscv64"))]
        unsafe {
            core::arch::asm!("cbo.clean 0({0})", in(reg) &self.tail);
        }

        Ok(())
    }

    /// Pops a `TaskChunk` from the mailbox.
    #[inline(always)]
    pub fn pop(&self) -> Option<TaskChunk> {
        let current_head = self.head.load(Ordering::Relaxed);
        // Single Acquire on tail synchronizes with the producer's Release store.
        if current_head == self.tail.load(Ordering::Acquire) {
            return None;
        }

        let chunk = unsafe {
            let buffer_ptr = (*self.buffer.ptr).get().cast::<TaskChunk>();
            core::ptr::read(buffer_ptr.add(current_head))
        };

        let next_head = (current_head + 1) & MAILBOX_MASK;
        self.head.store(next_head, Ordering::Release);
        Some(chunk)
    }
}

/// Lock-free bounded MPSC ring buffer for external host-thread task injection.
///
/// Replaces the previous `Mailbox` + `SpinLock` pair: multiple host threads
/// can push concurrently via CAS on `tail` without spinning on a lock, while
/// the single owning worker drains via `pop` without CAS on `head`.
#[repr(C, align(64))]
pub struct ExternalMailbox {
    /// Producer claim counter (multi-producer CAS).
    pub tail: AtomicUsize,
    _pad0: [u8; 56],
    /// Consumer position (single-consumer: only the owning worker updates).
    pub head: AtomicUsize,
    _pad1: [u8; 56],
    /// Sequence-stamped ring slots.
    pub slots: HugeBuffer<[WarehouseSlot; MAILBOX_CAPACITY]>,
}

unsafe impl Sync for ExternalMailbox {}
unsafe impl Send for ExternalMailbox {}

impl ExternalMailbox {
    /// Creates an empty lock-free external mailbox with all slots initialized.
    #[must_use]
    #[inline(never)]
    pub fn new() -> Option<Self> {
        let mb = Self {
            tail: AtomicUsize::new(0),
            _pad0: [0; 56],
            head: AtomicUsize::new(0),
            _pad1: [0; 56],
            slots: HugeBuffer::new()?,
        };
        unsafe {
            let base = mb.slots.ptr.cast::<WarehouseSlot>();
            for i in 0..MAILBOX_CAPACITY {
                (*base.add(i)).seq.store(i, Ordering::Release);
            }
        }
        Some(mb)
    }

    /// Lock-free multi-producer push. Returns `Err(chunk)` if the ring is full.
    #[inline(always)]
    #[allow(clippy::result_large_err)]
    pub fn push(&self, chunk: TaskChunk) -> Result<(), TaskChunk> {
        let base = self.slots.ptr.cast::<WarehouseSlot>();
        let mut pos = self.tail.load(Ordering::Relaxed);
        loop {
            let slot = unsafe { &*base.add(pos & MAILBOX_MASK) };
            let seq = slot.seq.load(Ordering::Acquire);
            let diff = (seq.cast_signed()).wrapping_sub(pos.cast_signed());
            match diff.cmp(&0) {
                std::cmp::Ordering::Equal => {
                    #[cfg(not(loom))]
                    let cas = self.tail.compare_exchange_weak(
                        pos,
                        pos.wrapping_add(1),
                        Ordering::Relaxed,
                        Ordering::Relaxed,
                    );
                    #[cfg(loom)]
                    let cas = self.tail.compare_exchange(
                        pos,
                        pos.wrapping_add(1),
                        Ordering::Relaxed,
                        Ordering::Relaxed,
                    );
                    if cas.is_ok() {
                        unsafe { (*slot.chunk.get()).write(chunk) };
                        slot.seq.store(pos.wrapping_add(1), Ordering::Release);
                        return Ok(());
                    }
                    core::hint::spin_loop();
                    pos = self.tail.load(Ordering::Relaxed);
                }
                std::cmp::Ordering::Less => return Err(chunk),
                std::cmp::Ordering::Greater => {
                    core::hint::spin_loop();
                    pos = self.tail.load(Ordering::Relaxed);
                }
            }
        }
    }

    /// Single-consumer pop. Only called by the owning worker thread.
    #[inline(always)]
    pub fn pop(&self) -> Option<TaskChunk> {
        let base = self.slots.ptr.cast::<WarehouseSlot>();
        let pos = self.head.load(Ordering::Relaxed);
        let slot = unsafe { &*base.add(pos & MAILBOX_MASK) };
        let seq = slot.seq.load(Ordering::Acquire);
        let diff = (seq.cast_signed()).wrapping_sub(pos.wrapping_add(1).cast_signed());
        if diff == 0 {
            let chunk = unsafe { (*slot.chunk.get()).assume_init_read() };
            slot.seq
                .store(pos.wrapping_add(MAILBOX_CAPACITY), Ordering::Release);
            self.head.store(pos.wrapping_add(1), Ordering::Relaxed);
            Some(chunk)
        } else {
            None
        }
    }
}

/// A single slot in the warehouse ring.
///
/// Vyukov-style bounded MPMC: each slot holds a sequence number that producers
/// and consumers compare against their claimed position. Slots are 64-byte
/// aligned individually so concurrent producers on adjacent slots never share
/// a cache line. The chunk payload is `MaybeUninit` because slots are
/// initialized lazily on first push.
#[repr(C, align(64))]
pub struct WarehouseSlot {
    /// Sequence: equals `pos` when slot is ready to be written by a producer
    /// at position `pos`; equals `pos + 1` when ready to be read by the
    /// consumer at position `pos`; equals `pos + CAPACITY` after the consumer
    /// reclaims the slot for the next round.
    pub seq: AtomicUsize,
    /// Payload — only valid while `seq == claim_pos + 1`.
    pub chunk: UnsafeCell<MaybeUninit<TaskChunk>>,
}

/// Bounded MPMC ring buffer used as the scheduler-level emergency backlog.
///
/// Cache-line layout (each `repr(C, align(64))` field starts a fresh line):
///   Line 0: `backlog` — single hot atomic checked by every worker on every
///           tier-0 iteration. Isolated so producer/consumer writes to head
///           and tail never invalidate it on remote cores.
///   Line 1: `tail` — written by every producer on push (high contention when
///           warehouse is active, dead-cold otherwise).
///   Line 2: `head` — written by every consumer on pop.
///   Line 3+: 32 768 individually 64-byte-padded slots.
#[repr(C, align(64))]
pub struct Warehouse {
    /// Approximate count of resident chunks. Workers fast-path-check this
    /// with a single `Relaxed` load each tick — it must NEVER share a cache
    /// line with the producer/consumer indices.
    pub backlog: AtomicU32,
    _pad0: [u8; 60],

    /// Producer claim counter.
    pub tail: AtomicUsize,
    _pad1: [u8; 56],

    /// Consumer claim counter.
    pub head: AtomicUsize,
    _pad2: [u8; 56],

    /// Ring buffer. Each slot is individually padded to its own cache line.
    pub slots: HugeBuffer<[WarehouseSlot; WAREHOUSE_CAPACITY]>,
}

unsafe impl Sync for Warehouse {}
unsafe impl Send for Warehouse {}

impl Warehouse {
    /// Creates an empty warehouse with all slots seq-initialised to their index.
    #[must_use]
    #[inline(never)]
    pub fn new() -> Option<Self> {
        let wh = Self {
            backlog: AtomicU32::new(0),
            _pad0: [0; 60],
            tail: AtomicUsize::new(0),
            _pad1: [0; 56],
            head: AtomicUsize::new(0),
            _pad2: [0; 56],
            slots: HugeBuffer::new()?,
        };
        // Initialise sequence numbers: slot i starts at seq=i so the first
        // producer at position i sees diff = 0 and can claim it.
        unsafe {
            let base = wh.slots.ptr.cast::<WarehouseSlot>();
            for i in 0..WAREHOUSE_CAPACITY {
                (*base.add(i)).seq.store(i, Ordering::Release);
            }
        }
        Some(wh)
    }

    /// Pushes a chunk into the warehouse. Returns `Err(chunk)` if full.
    ///
    /// Cold path: only entered when normal mailbox routes are saturated.
    ///
    /// Under high concurrency, the `Greater` and CAS-failure branches are the
    /// source of CAS storms: all contending producers reload `tail` in lock-step
    /// and hammer the same next slot simultaneously.  The fix is a staggered
    /// per-worker exponential back-off (see [`warehouse_backoff`]) that spreads
    /// retry windows across different instruction-cycle offsets, dissolving the
    /// thundering herd without introducing OS scheduler latency.
    #[inline(always)]
    #[allow(clippy::result_large_err)]
    pub fn push(&self, chunk: TaskChunk) -> Result<(), TaskChunk> {
        let base = self.slots.ptr.cast::<WarehouseSlot>();

        // Read worker ID once before the retry loop so the TLS lookup cost is
        // not repeated on every CAS failure.  `usize::MAX` on host threads —
        // `wrapping_mul` keeps the formula valid for that sentinel too.
        let worker_id = crate::future_bridge::CURRENT_WORKER_ID.with(std::cell::Cell::get);

        let mut pos = self.tail.load(Ordering::Relaxed);
        let mut retry: u32 = 0;
        loop {
            let slot = unsafe { &*base.add(pos & WAREHOUSE_MASK) };
            let seq = slot.seq.load(Ordering::Acquire);
            let diff = (seq.cast_signed()).wrapping_sub(pos.cast_signed());
            match diff.cmp(&0) {
                std::cmp::Ordering::Equal => {
                    // Slot is ready for our position — try to claim by bumping tail.
                    // Under loom we use the strong form so spurious CAS failures are
                    // not treated as new branches (they would cause exponential state-
                    // space growth in loom's exhaustive-interleaving model).  The
                    // weak form is kept for production where it is cheaper.
                    #[cfg(not(loom))]
                    let cas_result = self.tail.compare_exchange_weak(
                        pos,
                        pos + 1,
                        Ordering::Relaxed,
                        Ordering::Relaxed,
                    );
                    #[cfg(loom)]
                    let cas_result = self.tail.compare_exchange(
                        pos,
                        pos + 1,
                        Ordering::Relaxed,
                        Ordering::Relaxed,
                    );
                    if cas_result.is_ok() {
                        unsafe { (*slot.chunk.get()).write(chunk) };
                        // Publish: subsequent Acquire on seq by the consumer
                        // synchronises with this Release and sees the payload.
                        slot.seq.store(pos + 1, Ordering::Release);
                        // `backlog` is a liveness/scheduling hint only (read by
                        // `is_busy`, itself Relaxed) — no proof relies on an
                        // ordering guarantee for it beyond eventual consistency
                        // with the CAS-protected head/tail indices.
                        self.backlog.fetch_add(1, Ordering::Relaxed);
                        return Ok(());
                    }
                    // CAS lost to a concurrent producer on the same slot.
                    // Back off before reloading to reduce coherence-bus traffic
                    // and give the winner time to publish its seq update.
                    warehouse_backoff(worker_id, retry);
                    retry = retry.saturating_add(1);
                    pos = self.tail.load(Ordering::Relaxed);
                }
                std::cmp::Ordering::Less => {
                    // Slot is from a previous round still being drained — full.
                    return Err(chunk);
                }
                std::cmp::Ordering::Greater => {
                    // Another producer already claimed `pos` and bumped `tail`
                    // past us.  Without back-off every producer immediately
                    // reloads and races for the same new `tail` value, forming
                    // a CAS storm.  The staggered delay spreads their retries
                    // across distinct cycle windows so only one fires at a time.
                    warehouse_backoff(worker_id, retry);
                    retry = retry.saturating_add(1);
                    pos = self.tail.load(Ordering::Relaxed);
                }
            }
        }
    }

    /// Pops a chunk from the warehouse. Returns `None` if empty.
    ///
    /// Symmetric staggered back-off to [`Warehouse::push`]: multiple workers
    /// draining the warehouse simultaneously can produce an identical CAS storm
    /// on `head`.  Per-worker exponential avoidance spreads their retry windows.
    #[inline(always)]
    pub fn pop(&self) -> Option<TaskChunk> {
        let base = self.slots.ptr.cast::<WarehouseSlot>();

        let worker_id = crate::future_bridge::CURRENT_WORKER_ID.with(std::cell::Cell::get);

        let mut pos = self.head.load(Ordering::Relaxed);
        let mut retry: u32 = 0;
        loop {
            let slot = unsafe { &*base.add(pos & WAREHOUSE_MASK) };
            let seq = slot.seq.load(Ordering::Acquire);
            let diff = (seq.cast_signed()).wrapping_sub((pos + 1).cast_signed());
            match diff.cmp(&0) {
                std::cmp::Ordering::Equal => {
                    // Slot has a published chunk for our position — try to claim.
                    // Strong CAS under loom prevents spurious-failure branch explosion.
                    #[cfg(not(loom))]
                    let cas_result = self.head.compare_exchange_weak(
                        pos,
                        pos + 1,
                        Ordering::Relaxed,
                        Ordering::Relaxed,
                    );
                    #[cfg(loom)]
                    let cas_result = self.head.compare_exchange(
                        pos,
                        pos + 1,
                        Ordering::Relaxed,
                        Ordering::Relaxed,
                    );
                    if cas_result.is_ok() {
                        let chunk = unsafe { (*slot.chunk.get()).assume_init_read() };
                        // Release the slot for the next round (pos + CAPACITY).
                        slot.seq.store(pos + WAREHOUSE_CAPACITY, Ordering::Release);
                        // See the matching comment in `push`: `backlog` needs no
                        // ordering guarantee beyond eventual consistency.
                        self.backlog.fetch_sub(1, Ordering::Relaxed);
                        return Some(chunk);
                    }
                    // Lost the CAS to a concurrent consumer — back off before
                    // reloading so all consumers don't pile onto head at once.
                    warehouse_backoff(worker_id, retry);
                    retry = retry.saturating_add(1);
                    pos = self.head.load(Ordering::Relaxed);
                }
                std::cmp::Ordering::Less => {
                    return None;
                }
                std::cmp::Ordering::Greater => {
                    // Another consumer already claimed this slot; our view of
                    // `head` is stale.  Stagger before reloading.
                    warehouse_backoff(worker_id, retry);
                    retry = retry.saturating_add(1);
                    pos = self.head.load(Ordering::Relaxed);
                }
            }
        }
    }

    /// Hot-path probe: single Relaxed load on its own cache line.
    #[inline(always)]
    #[must_use]
    pub fn is_busy(&self) -> bool {
        self.backlog.load(Ordering::Relaxed) != 0
    }
}

/// Staggered exponential back-off for Warehouse MPMC CAS contention.
///
/// Every competing worker gets a **distinct** base delay derived from its
/// core ID so their retry windows are interleaved rather than synchronised.
/// The prime multiplier 7 ensures separation across typical small worker
/// counts (2–64 cores); the result is clamped to \[1, 32\] cycles.
///
/// Delay formula: `cycles = ((worker_id × 7) & 0x1F + 1) × 2^min(retry, 6)`
///
/// | worker | base | after 6 retries |
/// |--------|------|-----------------|
/// |   0    |   1  |       64 cy     |
/// |   1    |   8  |      512 cy     |
/// |   3    |  22  |     1 408 cy    |
/// |   7    |  50  |     3 200 cy    |
///
/// Each loop iteration is a single `nop` — precisely **1 clock cycle** at
/// base frequency.  This is fundamentally different from
/// `core::hint::spin_loop()` (which emits `PAUSE` ≈ 100 cy on modern Intel
/// and is identical for every caller), and from a `black_box` loop (whose
/// duration is compiler- and micro-architecture-dependent).  The inline-asm
/// NOP loop is the only approach that gives both sub-cycle granularity and
/// zero variance between workers at the same retry depth.
///
/// The `#[inline(never)]` prevents label collisions when the function is
/// instantiated at multiple call sites; the `#[cold]` annotation ensures the
/// compiler doesn't hoist or speculatively execute the delay on the hot path.
#[cold]
#[inline(never)]
fn warehouse_backoff(worker_id: usize, retry: u32) {
    let base = (worker_id.wrapping_mul(7) & 0x1F).wrapping_add(1) as u64;
    // Cap exponent at 6 to keep the worst-case wait under ~3 200 cycles (≈ 1 µs @ 3 GHz).
    let cycles = base << u64::from(retry.min(6));

    // x86 / x86_64 — Intel syntax, counted NOP loop.
    // `dec` sets ZF when the result reaches zero; `jnz` exits at that point.
    // We do NOT include `preserves_flags` because `dec` intentionally modifies EFLAGS.
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    // SAFETY: pure counted NOP loop; touches only the counter register and EFLAGS.
    unsafe {
        core::arch::asm!(
            "2:",
            "nop",
            "dec {n}",
            "jnz 2b",
            n = inout(reg) cycles => _,
            options(nostack),
        );
    }

    // AArch64 — `subs` sets the NE condition flag; `b.ne` exits when zero.
    #[cfg(target_arch = "aarch64")]
    // SAFETY: pure counted NOP loop; touches only the counter register and NZCV.
    unsafe {
        core::arch::asm!(
            "2:",
            "nop",
            "subs {n}, {n}, #1",
            "b.ne 2b",
            n = inout(reg) cycles => _,
            options(nostack),
        );
    }

    // RISC-V 64 — `addi` with -1, branch-if-nonzero.
    #[cfg(target_arch = "riscv64")]
    // SAFETY: pure counted NOP loop; touches only the counter register.
    unsafe {
        core::arch::asm!(
            "2:",
            "nop",
            "addi {n}, {n}, -1",
            "bnez {n}, 2b",
            n = inout(reg) cycles => _,
            options(nostack),
        );
    }

    // LoongArch64 — `addi.d` with -1, branch-if-nonzero.
    #[cfg(target_arch = "loongarch64")]
    // SAFETY: pure counted NOP loop; touches only the counter register.
    unsafe {
        core::arch::asm!(
            "2:",
            "nop",
            "addi.d {n}, {n}, -1",
            "bnez {n}, 2b",
            n = inout(reg) cycles => _,
            options(nostack),
        );
    }

    // Fallback for architectures without hand-written asm.
    // `black_box` prevents the compiler from eliminating the loop body as a
    // dead no-op; actual timing accuracy is best-effort on this path.
    #[cfg(not(any(
        target_arch = "x86",
        target_arch = "x86_64",
        target_arch = "aarch64",
        target_arch = "riscv64",
        target_arch = "loongarch64"
    )))]
    {
        for i in 0_u64..cycles {
            core::hint::black_box(i);
        }
    }
}

/// Hardware-specific CPU hierarchy information.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CpuLevel {
    /// Physical Core ID.
    pub core_id: u16,
    /// Core Complex (CCX) ID.
    pub ccx_id: u16,
    /// NUMA Node ID.
    pub numa_id: u16,
}

pub use crate::common_types::TopologyMode;

/// Computes the per-worker absolute-backlog `>>` shift for a scheduler of
/// `total_cores` workers (see [`LOAD_SCALE_REFERENCE_N`]).
///
/// `100%` load is defined as `queue_len == 1 << shift`. We want that point
/// to scale as `1/N` (each worker's fair share of a fixed-size burst
/// shrinks as there are more peers to share it with), anchored so
/// `total_cores == LOAD_SCALE_REFERENCE_N` reproduces
/// `LOAD_SCALE_REFERENCE_SHIFT` exactly (the crate's original, validated
/// `N=8` behaviour). Since both the reference and the shift are powers of
/// two, "scale the 100%-point by `N / reference`" is just "shift by
/// `ceil(log2(N)) - ceil(log2(reference))`", computed once here rather
/// than needing a runtime division in the hot [`Worker::update_load`] path.
#[inline(always)]
#[must_use]
#[allow(clippy::cast_possible_truncation)]
fn load_scale_shift_for(total_cores: usize) -> u8 {
    const fn ceil_log2(n: usize) -> u8 {
        if n <= 1 {
            0
        } else {
            n.next_power_of_two().trailing_zeros() as u8
        }
    }
    let reference_log2 = ceil_log2(LOAD_SCALE_REFERENCE_N);
    let n_log2 = ceil_log2(total_cores.max(1));
    // `strict_add`: `LOAD_SCALE_REFERENCE_SHIFT + reference_log2` is a
    // small, fixed compile-time-knowable sum (13 + a handful of log2 bits)
    // that can never legitimately overflow `u8` — panicking loudly if it
    // somehow did is preferable to silently wrapping. The subsequent
    // `saturating_sub`/`clamp` are the actual, intentionally-saturating
    // policy: larger N subtracts more, shrinking the shift (and thus the
    // 100%-point `1 << shift`), exactly the "smaller fair share at larger
    // N" behaviour this function exists for.
    LOAD_SCALE_REFERENCE_SHIFT
        .strict_add(reference_log2)
        .saturating_sub(n_log2)
        .clamp(LOAD_SCALE_SHIFT_MIN, LOAD_SCALE_SHIFT_MAX)
}

/// Execution unit managed by a single OS thread.
///
/// Cache-line layout (repr C, 64-byte aligned):
///   Line 0 (0–63):   cpu, `load_level`, `deflection_threshold`, `local_head`, `local_tail`, ticks,
///                     `last_polled_signal`, `queue_ewma`, `push_count`, `load_scale_shift`
///   Line 1 (64–127): `event_signal` — isolated to prevent false-sharing with line 0
///                     (`signal_worker` on remote cores writes here; local worker reads line 0)
///   Line 2+ (128+):  `local_queue` buffer, `polling_order`
#[repr(C, align(64))]
pub struct Worker {
    /// Hierarchy information for this worker's core.
    pub cpu: CpuLevel,
    /// Current load level (0-100).
    pub load_level: AtomicU8,
    /// Load threshold above which tasks are deflected to peers.
    pub deflection_threshold: AtomicU8,
    /// Head of the local queue. Single-producer-single-consumer: only this worker touches it.
    pub local_head: AtomicUsize,
    /// Tail of the local queue.
    pub local_tail: AtomicUsize,
    /// Total scheduler ticks executed.
    pub ticks: u64,
    /// The `event_signal` value last observed by a `poll_mailboxes` call
    /// that fully drained every mailbox row to empty. `poll_mailboxes`
    /// compares this against the live `event_signal` to skip its O(N)
    /// mailbox scan and the `update_load`/`tick` EWMA recompute entirely
    /// when nothing has been pushed to any of this worker's mailboxes
    /// since the last full drain — see `poll_mailboxes`'s doc comment for
    /// why an early exit (local queue nearing capacity) must leave this
    /// stale rather than advance it. Plain `Cell`, not atomic, for the
    /// same single-owner reason as `queue_ewma`. Declared here (before
    /// `queue_ewma`) so `repr(C)` doesn't need to insert alignment padding
    /// between `ticks` and this `u32`-aligned field.
    last_polled_signal: core::cell::Cell<u32>,
    /// Exponential moving average of this worker's own recent
    /// `local_queue_len()`, used as the "recent normal" baseline for the
    /// relative-anomaly half of `load_level` (see [`EWMA_ALPHA`]). Plain
    /// `Cell`, not atomic: only the owning worker thread ever reads or
    /// writes it (every call site of [`Worker::push_local`] and
    /// `poll_mailboxes` runs on this worker's own thread), so it needs no
    /// atomicity, just the interior mutability to be updatable through
    /// `&self`. Declared before the smaller `push_count`/`load_scale_shift`
    /// fields below so `repr(C)` doesn't need to insert alignment padding
    /// between them (`f32` needs 4-byte alignment; placing it last among
    /// same-line fields could otherwise strand it on an unaligned offset).
    queue_ewma: core::cell::Cell<f32>,
    /// Count of same-core enqueues since the last `load_level` refresh
    /// (see [`LOAD_REFRESH_PERIOD`]). `u16`, not `u32`: the periodic
    /// `trailing_zeros` check only ever cares about low-order bits, so a
    /// smaller counter that wraps more often costs nothing but one extra
    /// (harmless — `update_load` is idempotent) refresh every 65 536
    /// pushes, in exchange for using a third less of this cache line. Plain
    /// `Cell`, not atomic, for the same reason as `queue_ewma`.
    push_count: core::cell::Cell<u16>,
    /// Precomputed `>>` shift for the absolute-backlog half of
    /// `load_level` (see [`LOAD_SCALE_REFERENCE_N`]), derived once from
    /// this worker's `total_cores` at construction. `u8`: shift amounts
    /// never exceed [`LOAD_SCALE_SHIFT_MAX`], so a full word would only
    /// waste cache-line space. Plain field, not atomic: fixed for the
    /// worker's entire lifetime, and never read or written by any other
    /// thread.
    load_scale_shift: u8,
    // Fill cache line 0 to 64 bytes.
    // cpu(6) + load_level(1) + deflection_threshold(1) + local_head(8) + local_tail(8) + ticks(8)
    //   + last_polled_signal(4) + queue_ewma(4) + push_count(2) + load_scale_shift(1) = 43
    _pad0: [u8; 21],

    /// Counter for hardware-assisted wakeups (WFE/umonitor).
    /// Isolated on its own cache line: remote workers write here via `signal_worker`,
    /// which would otherwise false-share with the hot `local_head/local_tail` above.
    pub event_signal: AtomicU32,
    // Fill cache line 1 to 64 bytes: 4 bytes used, 60 bytes pad.
    _pad1: [u8; 60],

    /// Local SPSC execution queue (huge-page backed).
    pub local_queue: HugeBuffer<[TaskIndex; LOCAL_QUEUE_CAPACITY]>,
    /// Ordered list of peer core IDs for mailbox polling.
    pub polling_order: Vec<usize>,
}

unsafe impl Sync for Worker {}
unsafe impl Send for Worker {}

impl Worker {
    /// Creates a new `Worker` and calculates its CCX-aware polling order.
    #[inline(never)]
    #[must_use]
    #[allow(clippy::cast_possible_truncation)]
    pub fn new(cpu: CpuLevel, total_cores: usize) -> Option<Self> {
        let mut polling_order = Vec::with_capacity(total_cores - 1);
        let my_core = cpu.core_id as usize;
        let my_ccx = cpu.ccx_id;

        for i in 0..total_cores {
            if i != my_core && (i / 8) as u16 == my_ccx {
                polling_order.push(i);
            }
        }
        for offset in 0..total_cores {
            let i = (my_core + offset) % total_cores;
            if i != my_core && (i / 8) as u16 != my_ccx {
                polling_order.push(i);
            }
        }

        Some(Self {
            cpu,
            load_level: AtomicU8::new(0),
            deflection_threshold: AtomicU8::new(80),
            local_head: AtomicUsize::new(0),
            local_tail: AtomicUsize::new(0),
            ticks: 0,
            last_polled_signal: core::cell::Cell::new(0),
            queue_ewma: core::cell::Cell::new(0.0),
            push_count: core::cell::Cell::new(0),
            load_scale_shift: load_scale_shift_for(total_cores),
            _pad0: [0; 21],
            event_signal: AtomicU32::new(0),
            _pad1: [0; 60],
            local_queue: HugeBuffer::new()?,
            polling_order,
        })
    }

    /// Returns the current number of tasks in the local queue.
    #[inline(always)]
    pub fn local_queue_len(&self) -> usize {
        let head = self.local_head.load(Ordering::Relaxed);
        let tail = self.local_tail.load(Ordering::Relaxed);
        tail.wrapping_sub(head) & LOCAL_QUEUE_MASK
    }

    /// Updates the `load_level` from a caller-supplied queue length.
    ///
    /// Takes `queue_len` instead of calling [`Worker::local_queue_len`] itself:
    /// every current caller (`poll_mailboxes`) already tracks the length
    /// incrementally as it drains mailboxes, so recomputing it here would mean
    /// two more redundant atomic loads of `local_head`/`local_tail` on every
    /// scheduler tick. Returns the freshly computed load so callers that need
    /// it right after (e.g. [`Worker::tick`]) can reuse it instead of
    /// re-issuing an atomic load against the value this call just stored.
    ///
    /// `load_level` is `max` of two independent signals:
    /// * an **absolute-backlog** signal, `queue_len` scaled against a
    ///   per-worker, N-aware `100%` point ([`load_scale_shift_for`]) —
    ///   a fixed, deterministic ceiling that alone is enough to guarantee
    ///   deflection eventually triggers no matter what the second signal
    ///   does (the property [`Worker::tick`]'s bounded-dispatch-round
    ///   reasoning can rely on without needing to model the EWMA at all);
    /// * a **relative-anomaly** signal comparing `queue_len` against this
    ///   worker's own EWMA-tracked recent-normal depth, which reacts fast
    ///   to a burst hitting a previously idle-or-light worker regardless of
    ///   `N`, and — unlike the absolute signal alone — does *not* mistake
    ///   sustained, uniformly-high load across every worker for unfairness
    ///   (each worker's own baseline rises to match real sustained load,
    ///   so it stops looking anomalous, whereas the absolute signal has no
    ///   way to distinguish "busy because unfairly loaded" from "busy
    ///   because the whole system genuinely is").
    ///
    /// Taking the `max` means the relative signal can only make deflection
    /// trigger *earlier* than the absolute ceiling alone would, never
    /// later — so it can only improve on the deterministic guarantee, not
    /// weaken it.
    #[inline(always)]
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        clippy::cast_precision_loss
    )]
    pub fn update_load(&self, queue_len: usize) -> u8 {
        // EWMA update: ewma += EWMA_ALPHA * (sample - ewma). `algebraic_*`
        // rather than the plain `+`/`-`/`*` operators: this is the one
        // place on the scheduling hot path doing real floating-point work,
        // and the algebraic family lets the compiler reassociate/fuse
        // (e.g. into an FMA) the way it could for any other arithmetic
        // expression, without the strict IEEE-754 evaluation-order
        // guarantees `+`/`-`/`*` carry (guarantees this EWMA has no
        // correctness dependency on, since it's already an approximation).
        let sample = queue_len as f32;
        let ewma_prev = self.queue_ewma.get();
        let ewma_new =
            ewma_prev.algebraic_add(EWMA_ALPHA.algebraic_mul(sample.algebraic_sub(ewma_prev)));
        self.queue_ewma.set(ewma_new);

        let absolute_pct =
            core::cmp::min((queue_len as u64 * 100) >> self.load_scale_shift, 100) as f32;

        let baseline = ewma_new.max(EWMA_MIN_BASELINE);
        let relative_pct = (sample.algebraic_mul(100.0)
            / baseline.algebraic_mul(EWMA_ANOMALY_MULTIPLIER))
        .min(100.0);

        let load = absolute_pct.max(relative_pct) as u8;
        self.load_level.store(load, Ordering::Relaxed);
        load
    }

    /// Performs internal maintenance tasks (e.g., adaptive threshold updates).
    ///
    /// `load` is the value [`Worker::update_load`] just stored into
    /// `load_level` — passed in rather than re-read, since this worker is the
    /// only writer and already holds it.
    #[inline(always)]
    pub fn tick(&mut self, load: u8) {
        self.ticks = self.ticks.wrapping_add(1);
        if self.ticks.trailing_zeros() >= 10 {
            let current_thresh = self.deflection_threshold.load(Ordering::Relaxed);

            let new_thresh = if load > 90 {
                current_thresh.saturating_sub(5).max(40)
            } else if load < 30 {
                current_thresh.saturating_add(5).min(95)
            } else {
                current_thresh
            };

            self.deflection_threshold
                .store(new_thresh, Ordering::Relaxed);
        }
    }

    /// Pushes a single task into the local queue. Returns true if successful.
    ///
    /// Computes the queue length inline from a single `tail` load shared with
    /// the write below, instead of calling `local_queue_len()` — which would
    /// reload `tail` a second time on top of `head`. Only this worker thread
    /// ever touches `local_tail`, so the two reads are always identical; the
    /// second one was pure redundant atomic traffic on this hot enqueue path.
    ///
    /// Also refreshes `load_level` every [`LOAD_REFRESH_PERIOD`] pushes —
    /// see that constant's doc comment for why a same-core enqueue burst
    /// (whether from one fiber spawning many children in a tight loop, or
    /// many small fibers cascading through their own dispatch cycles)
    /// would otherwise leave `enqueue_deflect` reading a permanently stale
    /// `load_level` no matter how large the backlog actually grows.
    #[inline(always)]
    pub fn push_local(&self, task: TaskIndex) -> bool {
        let tail = self.local_tail.load(Ordering::Relaxed);
        let head = self.local_head.load(Ordering::Relaxed);
        let queue_len = tail.wrapping_sub(head) & LOCAL_QUEUE_MASK;
        if queue_len >= LOCAL_QUEUE_CAPACITY - 1 {
            return false;
        }
        unsafe {
            let buffer_ptr = self.local_queue.ptr.cast::<TaskIndex>();
            *buffer_ptr.add(tail) = task;
        }
        // Relaxed: only this worker thread reads local_tail.
        self.local_tail
            .store((tail + 1) & LOCAL_QUEUE_MASK, Ordering::Relaxed);

        let pushes = self.push_count.get().wrapping_add(1);
        self.push_count.set(pushes);
        if pushes.trailing_zeros() >= LOAD_REFRESH_PERIOD.trailing_zeros() {
            self.update_load(queue_len + 1);
        }
        true
    }

    /// Inserts a single task at the **front** of the local queue.
    ///
    /// Used for [`crate::api::Priority::Critical`] fibers, whose contract is
    /// "always local queue front": the task is written at `head - 1` and
    /// `head` is stepped back over it, so the very next `dispatch_loop`
    /// iteration pops it before anything that was already queued.
    ///
    /// Safe without any additional synchronisation because `local_head` is
    /// owned by this worker thread alone (exactly like `local_tail` in
    /// [`Worker::push_local`]); `head - 1` is guaranteed to be a free slot
    /// by the same capacity check `push_local` uses, since the queue holds
    /// at most `LOCAL_QUEUE_CAPACITY - 1` entries.
    #[inline(always)]
    pub fn push_front(&self, task: TaskIndex) -> bool {
        let head = self.local_head.load(Ordering::Relaxed);
        let tail = self.local_tail.load(Ordering::Relaxed);
        let queue_len = tail.wrapping_sub(head) & LOCAL_QUEUE_MASK;
        if queue_len >= LOCAL_QUEUE_CAPACITY - 1 {
            return false;
        }
        let new_head = head.wrapping_sub(1) & LOCAL_QUEUE_MASK;
        unsafe {
            let buffer_ptr = self.local_queue.ptr.cast::<TaskIndex>();
            *buffer_ptr.add(new_head) = task;
        }
        // Relaxed: only this worker thread reads local_head.
        self.local_head.store(new_head, Ordering::Relaxed);

        // Keep `load_level` honest about the backlog this push adds — same
        // periodic refresh `push_local` performs, for the same reason.
        let pushes = self.push_count.get().wrapping_add(1);
        self.push_count.set(pushes);
        if pushes.trailing_zeros() >= LOAD_REFRESH_PERIOD.trailing_zeros() {
            self.update_load(queue_len + 1);
        }
        true
    }

    /// Enqueues `task` locally, honouring its priority's insertion rule.
    ///
    /// Collapses to exactly [`Worker::push_local`] — the previous, only
    /// behaviour — for every priority except `Critical`, so the common path
    /// pays one predictable, always-false branch on a value the caller
    /// already has in a register.
    #[inline(always)]
    pub fn push_local_priority(&self, task: TaskIndex, priority: crate::api::Priority) -> bool {
        if priority.jumps_queue() {
            self.push_front(task) || self.push_local(task)
        } else {
            self.push_local(task)
        }
    }

    /// Pushes a batch of tasks into the local queue.
    ///
    /// CALLER CONTRACT: caller must guarantee `local_queue_len() + chunk.count`
    /// stays under `LOCAL_QUEUE_CAPACITY`. The `route_chunk` / `drain_warehouse`
    /// paths enforce this via `LOCAL_QUEUE_HIGH_WATERMARK`.
    #[inline]
    pub fn push_batch(&mut self, chunk: &TaskChunk, cur_len: usize, fixed_head: usize) {
        let count = chunk.count as usize;
        // Compute exact tail offset from cached invariants to avoid redundant atomic load
        let tail = fixed_head.wrapping_add(cur_len) & LOCAL_QUEUE_MASK;
        let end_idx = tail.wrapping_add(count);

        if end_idx <= LOCAL_QUEUE_CAPACITY {
            unsafe {
                core::ptr::copy_nonoverlapping(
                    chunk.tasks.as_ptr(),
                    (*self.local_queue.ptr).as_mut_ptr().add(tail),
                    count,
                );
            }
        } else {
            let first_part = LOCAL_QUEUE_CAPACITY - tail;
            let second_part = count - first_part;
            unsafe {
                core::ptr::copy_nonoverlapping(
                    chunk.tasks.as_ptr(),
                    (*self.local_queue.ptr).as_mut_ptr().add(tail),
                    first_part,
                );
                core::ptr::copy_nonoverlapping(
                    chunk.tasks.as_ptr().add(first_part),
                    (*self.local_queue.ptr).as_mut_ptr(),
                    second_part,
                );
            }
        }
        // Relaxed: push_batch is only called from the local worker thread.
        self.local_tail
            .store(end_idx & LOCAL_QUEUE_MASK, Ordering::Relaxed);
    }

    /// Pops a single task index from the local queue without executing it.
    ///
    /// Academic-only: lets the `benchmark`-feature comparison harness
    /// (`src/benchmark/dta_harness.rs`) drive the real `DtaScheduler`
    /// queueing/mailbox/deflection machinery over synthetic closure-based
    /// tasks instead of real fibers, so the scheduling-algorithm comparison
    /// against the pure-work-stealing baseline isn't confounded by fiber
    /// context-switch cost (orthogonal to the scheduling question, and
    /// already characterised separately in `benches/scheduler_efficiency.rs`).
    /// Never compiled into a default build.
    #[cfg(feature = "benchmark")]
    #[inline(always)]
    pub fn pop_local(&self) -> Option<TaskIndex> {
        // Relaxed: local_head/local_tail are only accessed by this worker
        // thread, mirroring `dispatch_loop`'s access pattern exactly.
        let head = self.local_head.load(Ordering::Relaxed);
        if head == self.local_tail.load(Ordering::Relaxed) {
            return None;
        }
        let task = unsafe {
            let buffer_ptr = self.local_queue.ptr.cast::<TaskIndex>();
            *buffer_ptr.add(head)
        };
        self.local_head
            .store((head + 1) & LOCAL_QUEUE_MASK, Ordering::Relaxed);
        Some(task)
    }

    /// Primary execution loop for the worker thread.
    ///
    /// Drains the local queue, performs O(1) context alignment, and executes
    /// the context switch to the fiber.
    ///
    /// Returns `true` if at least one fiber was dispatched, `false` if the
    /// local queue was empty. The caller uses this instead of re-reading
    /// `local_head` before/after the call to detect activity.
    ///
    /// # Safety
    /// * `context_base` must point to the start of the `ContextPool` memory region.
    /// * `context_size` and `group_guard_size` must match the pool's initialized layout.
    #[inline(always)]
    pub unsafe fn dispatch_loop(&self, pool: &crate::memory_management::ContextPool) -> bool {
        // Relaxed: local_head and local_tail are only accessed by this worker thread.
        let mut head = self.local_head.load(Ordering::Relaxed);
        let mut tail = self.local_tail.load(Ordering::Relaxed);

        if head == tail {
            return false;
        }

        loop {
            if head == tail {
                // Fetch the latest tail just in case the previously executed task pushed new work
                tail = self.local_tail.load(Ordering::Relaxed);
                if head == tail {
                    break;
                }
            }

            let task = unsafe {
                let buffer_ptr = self.local_queue.ptr.cast::<TaskIndex>();
                *buffer_ptr.add(head)
            };

            head = (head + 1) & LOCAL_QUEUE_MASK;
            self.local_head.store(head, Ordering::Relaxed);

            let target_ptr = pool.get_context_ptr(task);

            // Hardware Prefetch: Bring FiberContext (header + state line 20) to L1
            // and prefetch the next queued task's context if available.
            #[cfg(target_arch = "x86_64")]
            unsafe {
                core::arch::x86_64::_mm_prefetch::<0>(target_ptr.cast::<i8>());
                core::arch::x86_64::_mm_prefetch::<0>(target_ptr.cast::<i8>().add(1280));
                if head != tail {
                    let next_task = *self.local_queue.ptr.cast::<TaskIndex>().add(head);
                    let next_ptr = pool.get_context_ptr(next_task);
                    core::arch::x86_64::_mm_prefetch::<0>(next_ptr.cast::<i8>());
                }
            }
            #[cfg(target_arch = "aarch64")]
            unsafe {
                core::arch::asm!("prfm pldl1keep, [{0}]", in(reg) target_ptr, options(nostack, preserves_flags));
                core::arch::asm!("prfm pldl1keep, [{0}, #1280]", in(reg) target_ptr, options(nostack, preserves_flags));
            }
            #[cfg(target_arch = "loongarch64")]
            unsafe {
                core::arch::asm!("preld 0, {0}, 0", in(reg) target_ptr, options(nostack, preserves_flags));
            }
            #[cfg(all(target_arch = "riscv64", feature = "hw-acceleration"))]
            unsafe {
                core::arch::asm!("prefetch.r 0({0})", in(reg) target_ptr, options(nostack, preserves_flags));
            }

            crate::future_bridge::CURRENT_FIBER.with(|c| c.set(target_ptr));

            unsafe {
                ((*target_ptr).switch_fn)(
                    &raw mut (*target_ptr).executor_regs,
                    &raw const (*target_ptr).regs,
                );
            }

            // Re-sync the cached head with `local_head` before continuing.
            //
            // The fiber we just ran may have spawned `Critical` children of
            // its own, which are `push_front`-ed into the very slot this
            // loop popped it from — moving `local_head` *backwards*. The
            // `head` local below is the value we stored on the way in, so
            // continuing with it would silently overwrite the front
            // insertion and strand those children forever (the tail-side
            // `push_local` never had this problem: the loop re-reads
            // `local_tail` every iteration).
            //
            // Relaxed: same-thread field, and this loop is the only place
            // that stores it while a fiber is on this thread's stack.
            head = self.local_head.load(Ordering::Relaxed);

            // Optimized lifecycle state machine: handle Finished, Notified, or Suspending transitions.
            let post_state = unsafe { (*target_ptr).state.load(Ordering::Acquire) };

            let mut final_state = post_state;
            if post_state == crate::memory_management::FiberStatus::Suspending as u32 {
                match unsafe {
                    (*target_ptr).state.compare_exchange(
                        crate::memory_management::FiberStatus::Suspending as u32,
                        crate::memory_management::FiberStatus::Yielded as u32,
                        Ordering::Release,
                        Ordering::Acquire,
                    )
                } {
                    Ok(_) => final_state = crate::memory_management::FiberStatus::Yielded as u32,
                    Err(actual) => final_state = actual,
                }
            }

            // Terminal states (Finished, Panicked, Cancelled)
            if final_state == crate::memory_management::FiberStatus::Finished as u32
                || final_state == crate::memory_management::FiberStatus::Panicked as u32
                || final_state == crate::memory_management::FiberStatus::Cancelled as u32
            {
                pool.free_context(task);
            } else if final_state == crate::memory_management::FiberStatus::Notified as u32 {
                // Cooperative yield or backpressure-induced suspension: re-enqueue.
                //
                // Re-push to the same local queue. We JUST popped this task, so the
                // queue has at least one slot free — push_local cannot fail here in
                // a well-formed state machine. debug_assert catches future bugs.
                //
                // The priority decides *where*: a `Critical` fiber goes back to
                // the front (its documented contract), everything else to the
                // back exactly as before. Reading it off the context we just
                // switched out of costs one load from a line the switch itself
                // already brought into L1.
                let priority = unsafe { (*target_ptr).priority };
                let pushed = self.push_local_priority(task, priority);
                debug_assert!(
                    pushed,
                    "DTA-V3 invariant: Notified re-enqueue must succeed (we just freed a slot by popping)"
                );
                // Return to allow mailbox polling and prevent live-locks on high contention.
                crate::future_bridge::CURRENT_FIBER.with(|c| c.set(core::ptr::null_mut()));
                return true;
            }
        }

        crate::future_bridge::CURRENT_FIBER.with(|c| c.set(core::ptr::null_mut()));
        true
    }
}

/// The Dtact-V3 Distributed Scheduler.
///
/// Manages a set of `Worker` units, the P2P Mailbox matrix for cross-core task
/// migration, and a single shared `Warehouse` that catches overflow chunks when
/// every per-core mailbox is saturated. The warehouse activates back-pressure:
/// while it holds chunks, external injections are diverted into it and workers
/// preferentially drain it before polling new mailbox traffic.
pub struct DtaScheduler {
    /// Thread-local worker states.
    pub workers: Vec<UnsafeCell<Worker>>,
    /// N x N Mailbox matrix for P2P communication. SPSC per cell — `mailboxes[i][j]`
    /// has worker `i` as its unique producer and worker `j` as its unique consumer.
    pub mailboxes: Vec<Vec<Mailbox>>,
    /// Lock-free MPSC mailboxes for tasks spawned from external host threads.
    pub external_mailboxes: Vec<ExternalMailbox>,
    /// Bitmask `workers.len() - 1` when `workers.len()` is a power of two, else `0`.
    worker_mask: usize,
    /// Active topology mode.
    pub topology: TopologyMode,
    /// Maximum hop count before a chunk is diverted to the warehouse.
    /// Derived from `num_workers / 2`; not user-tunable via Rust or C FFI.
    pub max_hops: u8,
    /// Shared MPMC overflow store + back-pressure flag.
    pub warehouse: Warehouse,
}

unsafe impl Sync for DtaScheduler {}
unsafe impl Send for DtaScheduler {}

impl DtaScheduler {
    /// Creates a new `DtaScheduler` for the specified number of workers.
    #[inline(never)]
    #[must_use]
    #[allow(clippy::cast_possible_truncation)]
    pub fn new(num_workers: usize, topology: TopologyMode) -> Self {
        let workers = Vec::from_fn(num_workers, |i| {
            UnsafeCell::new(
                Worker::new(
                    CpuLevel {
                        core_id: i as u16,
                        ccx_id: (i / 8) as u16,
                        numa_id: (i / 64) as u16,
                    },
                    num_workers,
                )
                .expect("Failed to initialize scheduler structures (Worker)"),
            )
        });
        let mailboxes = Vec::from_fn(num_workers, |_| {
            Vec::from_fn(num_workers, |_| {
                Mailbox::new().expect("Failed to initialize scheduler structures (Mailbox row)")
            })
        });
        let external_mailboxes = Vec::from_fn(num_workers, |_| {
            ExternalMailbox::new()
                .expect("Failed to initialize scheduler structures (External Mailbox)")
        });

        let worker_mask = if num_workers.is_power_of_two() {
            num_workers - 1
        } else {
            0
        };

        // max_hops = num_workers / 2 (clamped to u8). With 8 workers → 4 hops.
        // Single-worker (degenerate) → 0; first push failure goes straight to warehouse.
        let max_hops = core::cmp::min(num_workers / 2, u8::MAX as usize) as u8;

        Self {
            workers,
            mailboxes,
            external_mailboxes,
            worker_mask,
            topology,
            max_hops,
            warehouse: Warehouse::new()
                .expect("Failed to initialize scheduler structures (Warehouse)"),
        }
    }

    #[inline(always)]
    const fn fast_mod_workers(&self, x: usize) -> usize {
        if self.worker_mask != 0 {
            x & self.worker_mask
        } else if self.workers.len() == 1 {
            0
        } else {
            x % self.workers.len()
        }
    }

    /// Signals a worker that new work is available.
    ///
    /// The Release on `event_signal` synchronizes with the worker's Acquire load
    /// before WFE/umonitor in Tier 3. No OS call needed — fully user-space.
    #[inline(always)]
    pub(crate) fn signal_worker(&self, target_core: usize) {
        let worker = unsafe { &*self.workers[target_core].get() };
        worker.event_signal.fetch_add(1, Ordering::Release);

        #[cfg(all(
            feature = "hw-acceleration",
            any(target_arch = "x86", target_arch = "x86_64")
        ))]
        unsafe {
            // Optional UIPI signal to the target core.
            core::arch::asm!(
                "mov rax, {}",
                ".byte 0xf3, 0x0f, 0xc7, 0xf0",
                in(reg) target_core as u64,
                out("rax") _,
                options(nostack, preserves_flags),
            );
        }

        #[cfg(all(feature = "hw-acceleration", target_arch = "aarch64"))]
        unsafe {
            core::arch::asm!("sev", options(nostack, preserves_flags));
        }

        #[cfg(all(feature = "hw-acceleration", target_arch = "riscv64"))]
        unsafe {
            core::arch::asm!("csrw uipi, {0}", in(reg) target_core);
        }
    }

    /// Enqueue a task whose fiber may NOT be deflected (`SameThread` switchers,
    /// and every `Critical`-priority fiber).
    ///
    /// Routes strictly to `target_core` (the fiber's origin). On same-core push
    /// it is a single `push_local` (or `push_front` for `Critical`). On
    /// cross-core it uses the SPSC mailbox matrix (the current worker is the
    /// unique producer for `mailboxes[me][*]`) or the external mailbox if the
    /// caller is a non-worker thread. Pinned chunks NEVER enter the warehouse
    /// because warehouse drainers cannot honour fiber-to-thread pinning.
    #[inline(always)]
    pub fn enqueue_pinned(
        &self,
        target_core: usize,
        task: TaskIndex,
        priority: crate::api::Priority,
    ) -> bool {
        let n = self.workers.len();
        let target = self.fast_mod_workers(target_core);
        let current = crate::future_bridge::CURRENT_WORKER_ID.with(std::cell::Cell::get);

        if current == target {
            // Hot path: same-worker direct push. Single Relaxed access.
            let worker = unsafe { &*self.workers[target].get() };
            return worker.push_local_priority(task, priority);
        }

        // Cross-worker push: assemble a 1-task chunk and route via SPSC matrix
        // (current is fiber) or external mailbox (current is host thread).
        // The priority travels in the chunk so the receiving worker's
        // `route_chunk` honours it instead of re-deflecting blindly.
        let chunk = TaskChunk::single(task, priority);

        let ok = if current < n {
            // SAFETY: `current < n` was just checked, and `self.mailboxes`
            // is an `n`-by-`n` matrix built once in `DtaScheduler::new` —
            // both indices are always in bounds, but the compiler can't
            // see that `self.mailboxes.len() == n` across the constructor
            // boundary.
            unsafe {
                core::hint::assert_unchecked(current < self.mailboxes.len());
                core::hint::assert_unchecked(target < self.mailboxes[current].len());
            }
            self.mailboxes[current][target].push(chunk).is_ok()
        } else {
            self.external_mailboxes[target].push(chunk).is_ok()
        };

        if ok {
            #[cfg(feature = "benchmark")]
            if current < n {
                crate::benchmark::report_dta_hop(current, target);
            }
            self.signal_worker(target);
        }
        ok
    }

    /// Enqueue a task whose fiber MAY be deflected (`CrossThread` switchers).
    ///
    /// Honours topology mode and current load. When the warehouse is busy
    /// (`is_busy() == true`), diverts the task there immediately to relieve
    /// back-pressure on the per-core mailboxes (the soft-back-pressure feedback).
    ///
    /// `mode` is the *fiber's* deflection scope (see
    /// [`crate::api::SpawnBuilder::topology_mode`]), which normally inherits
    /// the runtime's topology: `Global` lets the target be any worker,
    /// `P2PMesh` confines it to the source's CCX neighbourhood, and
    /// `Pinned` suppresses deflection entirely.
    ///
    /// `priority` biases the stay-local-vs-deflect decision through
    /// [`crate::api::Priority::deflection_bias`]: `Low` fibers leave for a
    /// peer at a lower load, `High` ones only at a higher load, and
    /// `Normal` — the default — reproduces the original comparison exactly
    /// (`bias == 0`). `Critical` fibers never reach this function at all;
    /// `crate::wake_fiber` routes them through [`Self::enqueue_pinned`].
    #[inline(always)]
    pub fn enqueue_deflect(
        &self,
        source_core: usize,
        flow_id: u64,
        task: TaskIndex,
        affinity: crate::api::topology::Affinity,
        mode: TopologyMode,
        priority: crate::api::Priority,
    ) -> bool {
        // Soft back-pressure: if the warehouse already holds chunks, every new
        // task goes straight in. Single Relaxed load on an isolated cache line —
        // the cold path is the `#[cold]` divert_to_warehouse, branch-predicted
        // false on every well-behaved iteration.
        if self.warehouse.is_busy() {
            return self.divert_to_warehouse(task, priority);
        }

        let source = self.fast_mod_workers(source_core);
        let worker_ref = unsafe { &*self.workers[source].get() };
        let threshold = worker_ref
            .deflection_threshold
            .load(Ordering::Relaxed)
            .saturating_add_signed(priority.deflection_bias());
        let load = worker_ref.load_level.load(Ordering::Relaxed);

        // `core::hint::select_unpredictable` (stable since Rust 1.98 — see
        // this crate's MSRV): a direct, verified-branchless conditional
        // select, replacing the `source ^ ((source ^ target) & mask)`
        // XOR-trick this used to compute by hand for the same reason the
        // comments here already explained — the load/threshold comparison
        // is data-dependent and effectively unpredictable per task, so a
        // real branch would mispredict at roughly the deflection rate.
        // `select_unpredictable` states that intent directly instead of
        // relying on the optimizer recognizing a hand-written bit pattern.
        //
        // `may_deflect()` is false only for `Critical`, which
        // `crate::wake_fiber` already routes through `enqueue_pinned` —
        // re-checking it here keeps the "never deflected" contract true for
        // every other caller of this function too (benchmarks, the
        // comparison harness, embedders driving the scheduler directly).
        let deflect =
            priority.may_deflect() && !matches!(mode, TopologyMode::Pinned) && load > threshold;
        #[allow(clippy::cast_possible_truncation)]
        let h1 = (flow_id & 7) as usize;
        #[allow(clippy::cast_possible_truncation)]
        let h2 = ((flow_id >> 3) & 7 | 1) as usize;

        let target = if matches!(mode, TopologyMode::Global)
            && matches!(affinity, crate::api::topology::Affinity::Any)
        {
            let deflect_target = self.fast_mod_workers(source + h1 + h2);
            core::hint::select_unpredictable(deflect, deflect_target, source)
        } else if matches!(affinity, crate::api::topology::Affinity::SameNUMA) {
            let numa_base = source & !63;
            let local_idx = source & 63;
            let deflect_target = (local_idx + h1 + h2) % 64;
            let target_idx = core::hint::select_unpredictable(deflect, deflect_target, local_idx);
            self.fast_mod_workers(numa_base | target_idx)
        } else {
            // SameCCX or default (which pins deflection to local CCX under P2PMesh)
            let ccx_base = source & !7;
            let local_idx = source & 7;
            let deflect_target = (local_idx + h1 + h2) & 7;
            let target_idx = core::hint::select_unpredictable(deflect, deflect_target, local_idx);
            self.fast_mod_workers(ccx_base | target_idx)
        };

        let current = crate::future_bridge::CURRENT_WORKER_ID.with(std::cell::Cell::get);

        if current == target {
            let worker = unsafe { &*self.workers[target].get() };
            if worker.push_local_priority(task, priority) {
                return true;
            }
            // Local queue full — fall through to chunk routing
        }

        // Cross-worker (or local full): wrap in chunk and push, with hop fallback.
        let mut chunk = TaskChunk::single(task, priority);
        self.push_chunk_with_hop(current, target, &mut chunk)
    }

    /// Push a chunk to `initial_target`. If the mailbox is full, hop to a peer.
    /// After `max_hops` attempts, the chunk is parked in the warehouse.
    /// Returns `true` once the chunk has been deposited somewhere (mailbox or
    /// warehouse); only a true warehouse overflow panics.
    ///
    /// CRITICAL: `mailboxes[producer][producer]` (the self-column) is **never**
    /// polled — `Worker::polling_order` filters out `i == my_core`. Anything
    /// pushed there is permanently stranded. Both the entry target and every
    /// hopped target must therefore be coerced away from `producer` whenever
    /// the producer is itself a worker. The bare `(producer + 1 + 7·hop) % n`
    /// formula lands on `producer` for any `n` that divides `1 + 7·hop`
    /// (e.g. n=4 at `hop_count=1` → offset 8 → self), so we bump by one in that
    /// case instead of relying on the formula alone.
    fn push_chunk_with_hop(
        &self,
        producer: usize,
        initial_target: usize,
        chunk: &mut TaskChunk,
    ) -> bool {
        let n = self.workers.len();
        let mut target = initial_target;
        if producer < n && n > 1 && target == producer {
            target = self.fast_mod_workers(target + 1);
        }
        loop {
            let result = if producer < n {
                // Producer is a worker — use SPSC matrix.
                // SAFETY: `producer < n` just checked; `target` is always
                // `% n`-derived above. `self.mailboxes` is an `n`-by-`n`
                // matrix (see `enqueue_pinned`'s identical hint).
                unsafe {
                    core::hint::assert_unchecked(producer < self.mailboxes.len());
                    core::hint::assert_unchecked(target < self.mailboxes[producer].len());
                }
                self.mailboxes[producer][target].push(*chunk)
            } else {
                // Producer is a host thread — use lock-free external_mailbox.
                self.external_mailboxes[target].push(*chunk)
            };

            match result {
                Ok(()) => {
                    #[cfg(feature = "benchmark")]
                    if producer < n {
                        crate::benchmark::report_dta_hop(producer, target);
                    }
                    self.signal_worker(target);
                    return true;
                }
                Err(c) => {
                    *chunk = c;
                    if chunk.hop_count >= self.max_hops {
                        // Exhausted hops — park in warehouse (cold path).
                        return self.park_in_warehouse(*chunk);
                    }
                    chunk.hop_count = chunk.hop_count.saturating_add(1);
                    // ×7 is coprime to small worker counts for uniform spread,
                    // but for some (n, hop_count) pairs `(1 + 7·hop_count) % n`
                    // is 0, which would land us on the self-column. Bump past
                    // it. Host producers skip the check — external_mailboxes
                    // are indexed by target only and don't have a self-sink.
                    target = self
                        .fast_mod_workers(producer.wrapping_add(1 + chunk.hop_count as usize * 7));
                    if producer < n && n > 1 && target == producer {
                        target = self.fast_mod_workers(target + 1);
                    }
                }
            }
        }
    }

    /// Cold path: divert one task directly to the warehouse.
    #[cold]
    #[inline(never)]
    fn divert_to_warehouse(&self, task: TaskIndex, priority: crate::api::Priority) -> bool {
        let mut chunk = TaskChunk::single(task, priority);
        // Mark as already-exhausted-hops so any worker that drains it pushes
        // directly into its own queue without trying to re-deflect.
        chunk.hop_count = u8::MAX;
        self.park_in_warehouse(chunk)
    }

    /// Cold path: park a chunk in the warehouse. Panics on warehouse overflow.
    #[cold]
    #[inline(never)]
    fn park_in_warehouse(&self, chunk: TaskChunk) -> bool {
        assert!(
            self.warehouse.push(chunk).is_ok(),
            "DTA-V3: warehouse overflow — backlog exceeds {} chunks ({} tasks). \
             Application has scheduled tasks faster than the runtime can drain, \
             beyond emergency back-pressure capacity.",
            WAREHOUSE_CAPACITY,
            WAREHOUSE_CAPACITY * CHUNK_SIZE
        );
        true
    }

    /// Drain the warehouse into the current worker's local queue.
    ///
    /// Stops when either the warehouse is empty or the local queue is over the
    /// high-water mark. Each pop is direct `push_batch` (we pre-check space) —
    /// no further routing, no recursion back into the warehouse.
    ///
    /// Returns `true` if at least one chunk was drained, allowing the caller
    /// to detect activity without additional queue-length reads.
    #[cold]
    #[inline(never)]
    pub fn drain_warehouse(&self, current_core: usize) -> bool {
        let worker = unsafe { &mut *self.workers[current_core].get() };
        // Cap draining per call so a single worker doesn't monopolise the
        // warehouse while peers also want to help.
        let cap = 64usize;
        let mut drained = 0usize;

        // local_head is immutable during this function — cache it once.
        let fixed_head = worker.local_head.load(Ordering::Relaxed);
        let mut cur_len = worker
            .local_tail
            .load(Ordering::Relaxed)
            .wrapping_sub(fixed_head)
            & LOCAL_QUEUE_MASK;

        while drained < cap {
            if cur_len + CHUNK_SIZE > LOCAL_QUEUE_HIGH_WATERMARK {
                break;
            }
            match self.warehouse.pop() {
                Some(chunk) => {
                    worker.push_batch(&chunk, cur_len, fixed_head);
                    cur_len += chunk.count as usize;
                    drained += 1;
                }
                None => break,
            }
        }
        drained > 0
    }

    /// Polls all incoming mailboxes for the current core, routing each chunk
    /// through the 4-way branchless dispatch (`route_chunk`).
    ///
    /// Returns `true` if at least one chunk was received from any mailbox,
    /// allowing the caller to detect activity without extra queue-length reads.
    ///
    /// # Fast path: skip everything when nothing is pending
    ///
    /// `signal_worker` bumps `Worker::event_signal` once per successful
    /// mailbox push, at every push site (`enqueue_pinned`,
    /// `push_chunk_with_hop`, the external-mailbox push) — it already
    /// exists to wake a deeply-idle worker from WFE/umonitor. This function
    /// also uses it to skip its own body entirely — the O(N) scan over
    /// `polling_order` below, and the `update_load`/`tick` EWMA recompute
    /// at the end — when nothing has been pushed to any of this worker's
    /// mailboxes since the last call that fully drained them. Both
    /// production `run_worker_static` and the benchmark harness call this
    /// function unconditionally on every idle-loop iteration, so without
    /// this gate an idle worker pays a full N-mailbox scan plus a
    /// floating-point EWMA recompute on every spin — profiling
    /// (`benches/numa_information_cost.rs`) showed this dominating DTA's
    /// wall-clock cost far more than the scheduling algorithm itself.
    ///
    /// This mirrors `warehouse.is_busy()`'s existing role gating
    /// `drain_warehouse` (`run_worker_static`) — the mailbox matrix simply
    /// never had the equivalent cheap gate.
    ///
    /// **Why an early exit must leave the checkpoint stale**: the polling
    /// loops below can stop before a row is fully drained if the local
    /// queue nears capacity. If the checkpoint were unconditionally
    /// advanced to the observed `event_signal` value regardless, leftover
    /// chunks in that row could be stranded forever — nothing would force
    /// a re-scan unless an unrelated future push happens to bump the
    /// signal again. So the checkpoint only advances when every row was
    /// actually drained to empty; otherwise the next call retries
    /// unconditionally, self-resolving as soon as the local queue drains
    /// (at most one harmless redundant scan).
    ///
    /// `local_head` is cached once before the polling loops because it does
    /// not change here (we are only pushing work, not consuming). `local_tail`
    /// offsets are computed mathematically from invariants passed down to helper functions,
    /// eliminating redundant atomic reads in
    /// the capacity check compared to calling `local_queue_len()` each time.
    #[inline(always)]
    pub fn poll_mailboxes(&self, current_core: usize) -> bool {
        let worker = unsafe { &mut *self.workers[current_core].get() };

        let observed_signal = worker.event_signal.load(Ordering::Acquire);
        if observed_signal == worker.last_polled_signal.get() {
            return false;
        }

        // local_head is immutable during this function — cache it once.
        let fixed_head = worker.local_head.load(Ordering::Relaxed);
        let mut cur_len = worker
            .local_tail
            .load(Ordering::Relaxed)
            .wrapping_sub(fixed_head)
            & LOCAL_QUEUE_MASK;
        let mut received_any = false;
        let mut capacity_limited = false;

        let num_polls = worker.polling_order.len();
        for idx in 0..num_polls {
            let i = worker.polling_order[idx];
            // SAFETY: `polling_order` is built in `Worker::new` from
            // `0..total_cores` only, and `self.mailboxes` always has
            // exactly `total_cores` rows (`DtaScheduler::new` builds one
            // row per worker) — this bound always holds. The compiler
            // can't see that invariant across the constructor boundary,
            // so without this hint it inserts a bounds check on every
            // mailbox row lookup in this per-tick polling loop.
            unsafe { core::hint::assert_unchecked(i < self.mailboxes.len()) };
            let row = &self.mailboxes[i];

            loop {
                if cur_len + CHUNK_SIZE >= LOCAL_QUEUE_CAPACITY {
                    // Cold: the local queue nearing capacity is an edge
                    // condition, not the steady-state case this loop runs
                    // under.
                    core::hint::cold_path();
                    capacity_limited = true;
                    break;
                }
                // SAFETY: `current_core` is always a valid worker index —
                // every call site passes the caller's own worker index,
                // which is always `< n` — and every row of `self.mailboxes`
                // has exactly `n` columns (same construction as above).
                unsafe { core::hint::assert_unchecked(current_core < row.len()) };
                match row[current_core].pop() {
                    Some(chunk) => {
                        received_any = true;
                        let added =
                            self.route_chunk(worker, current_core, chunk, cur_len, fixed_head);
                        cur_len += added;
                    }
                    None => break,
                }
            }
        }

        // Poll the external mailbox last so external injection naturally yields
        // to internal CCX traffic when both are active.
        loop {
            if cur_len + CHUNK_SIZE >= LOCAL_QUEUE_CAPACITY {
                core::hint::cold_path();
                capacity_limited = true;
                break;
            }
            match self.external_mailboxes[current_core].pop() {
                Some(chunk) => {
                    received_any = true;
                    let added = self.route_chunk(worker, current_core, chunk, cur_len, fixed_head);
                    cur_len += added;
                }
                None => break,
            }
        }

        if !capacity_limited {
            worker.last_polled_signal.set(observed_signal);
        }

        let load = worker.update_load(cur_len);
        worker.tick(load);
        received_any
    }

    /// 4-way chunk router. The function-pointer table makes the
    /// hot routes (cases 01 and 11 → `push_local`) collapse to a single indirect
    /// call after the index is computed.
    ///
    /// The chunk's own priority class participates: a `Critical` chunk that
    /// arrives on a worker with no room left is parked in the warehouse
    /// rather than hopped onward. That is the last piece of "never
    /// deflected" — `wake_fiber` already routes such a fiber to its origin
    /// worker, but if that worker's queue is full the chunk still has to go
    /// *somewhere*, and between "may bounce across `max_hops` mailboxes" and
    /// "waits in the emergency backlog for the first worker with room", the
    /// latter is the one that guarantees the fiber runs soonest.
    #[inline(always)]
    #[allow(clippy::items_after_statements)]
    fn route_chunk(
        &self,
        worker: &mut Worker,
        current_core: usize,
        chunk: TaskChunk,
        cur_len: usize,
        fixed_head: usize,
    ) -> usize {
        let space_ok = (cur_len + chunk.count as usize) <= LOCAL_QUEUE_HIGH_WATERMARK;
        // `&&` short-circuits so the (already hot) flags byte is only
        // consulted on the rare no-space path.
        let hops_ok = chunk.hop_count < self.max_hops && chunk.priority().may_deflect();

        //   no space, no hops left  → warehouse
        //   space,    no hops left  → local (we already have room)
        //   no space, hops left     → deflect to peer
        //   space,    hops left     → local (preferred)
        // Using an if/else block allows the compiler to fully inline these target
        // functions and generate direct branches, rather than an indirect jump
        // through a function pointer array which introduces misprediction latency.
        if space_ok {
            let added = chunk.count as usize;
            self.route_local(worker, current_core, chunk, cur_len, fixed_head);
            added
        } else if hops_ok {
            self.route_deflect(worker, current_core, chunk);
            0
        } else {
            self.route_park(worker, current_core, chunk);
            0
        }
    }

    #[inline(always)]
    #[allow(clippy::unused_self)]
    fn route_local(
        &self,
        worker: &mut Worker,
        _core: usize,
        chunk: TaskChunk,
        cur_len: usize,
        fixed_head: usize,
    ) {
        worker.push_batch(&chunk, cur_len, fixed_head);
    }

    /// This code path utilizes branchless programming to eliminate mispredictions.
    /// Mark with `#[inline(always)]` to ensure the compiler optimizes the call site performance.
    #[inline(always)]
    fn route_park(&self, _worker: &mut Worker, _core: usize, chunk: TaskChunk) {
        let _ = self.park_in_warehouse(chunk);
    }

    /// This code path utilizes branchless programming to eliminate mispredictions.
    /// Mark with `#[inline(always)]` to ensure the compiler optimizes the call site performance.
    ///
    /// Like `push_chunk_with_hop`, the target must never equal `current_core`:
    /// `mailboxes[current_core][current_core]` is never polled (the self-column
    /// is filtered out of `Worker::polling_order`), so anything routed there
    /// is permanently stranded.
    #[inline(always)]
    fn route_deflect(&self, _worker: &mut Worker, current_core: usize, mut chunk: TaskChunk) {
        chunk.hop_count = chunk.hop_count.saturating_add(1);
        let n = self.workers.len();
        let mut target = (current_core.wrapping_add(1 + chunk.hop_count as usize * 7)) % n;
        if n > 1 && target == current_core {
            target = (target + 1) % n;
        }
        // SAFETY: `current_core` is always a valid worker index and
        // `target` is always `% n`-derived above; `self.mailboxes` is an
        // `n`-by-`n` matrix (see `enqueue_pinned`'s identical hint).
        unsafe {
            core::hint::assert_unchecked(current_core < self.mailboxes.len());
            core::hint::assert_unchecked(target < self.mailboxes[current_core].len());
        }
        match self.mailboxes[current_core][target].push(chunk) {
            Ok(()) => {
                #[cfg(feature = "benchmark")]
                crate::benchmark::report_dta_hop(current_core, target);
                self.signal_worker(target);
            }
            Err(c) => {
                let _ = self.park_in_warehouse(c);
            }
        }
    }

    /// Main heartbeat loop for a hardware worker thread with cooperative shutdown.
    ///
    /// Periodically polls local queues, mailboxes, and external queues for work.
    /// Supports cooperative shutdown via the provided atomic flag.
    #[inline]
    #[allow(clippy::too_many_lines)]
    pub fn run_worker_static(
        scheduler: &Self,
        current_core: usize,
        pool: &crate::memory_management::ContextPool,
        shutdown: &crate::sync::atomic::AtomicBool,
    ) {
        crate::future_bridge::CURRENT_WORKER_ID.with(|c| c.set(current_core));
        let mut idle_count: u32 = 0;

        loop {
            if shutdown.load(Ordering::Acquire) {
                return;
            }

            // 0. Emergency back-pressure: snapshot warehouse state once.
            //    The check is a single Relaxed load on an isolated cache line —
            //    perfectly branch-predicted false in the common case.
            //    We use the snapshot for both the drain decision (step 0) and
            //    the mailbox-gating decision (step 2), so the warehouse is not
            //    re-read mid-iteration. A one-iteration delay in leaving back-
            //    pressure mode is negligible; correctness is not affected.
            let warehouse_busy = scheduler.warehouse.is_busy();
            // Drain FIRST so we have tasks before dispatching.
            let mut activity = warehouse_busy && scheduler.drain_warehouse(current_core);

            // 1. Dispatch local tasks (all local queue accesses are Relaxed — single thread).
            //    dispatch_loop now returns whether it executed anything, so we
            //    no longer need to read local_head before and after the call.
            unsafe {
                let worker = &*scheduler.workers[current_core].get();
                activity |= worker.dispatch_loop(pool);
            }

            // 2. Poll incoming mailboxes — skipped while in back-pressure mode
            //    to avoid flooding an already-saturated local queue.
            //    poll_mailboxes returns whether any chunks arrived, replacing
            //    the old q_len_before / q_len_after pair of queue-length reads.
            if !warehouse_busy {
                activity |= scheduler.poll_mailboxes(current_core);
            }

            if activity {
                idle_count = 0;
                continue;
            }

            // 3. Adaptive Backoff (pure user-space — no OS syscalls)
            idle_count = idle_count.saturating_add(1);

            // Tier 1: Fast spin (low latency)
            if idle_count < 256 {
                core::hint::spin_loop();
                continue;
            }

            // Tier 2: Heavier hardware pause (power efficiency)
            if idle_count < 2048 {
                #[cfg(target_arch = "aarch64")]
                unsafe {
                    core::arch::asm!("yield", options(nostack, preserves_flags));
                }
                #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
                core::hint::spin_loop();
                #[cfg(all(feature = "hw-acceleration", target_arch = "riscv64"))]
                unsafe {
                    core::arch::asm!("pause", options(nostack, preserves_flags));
                }
                #[cfg(not(any(
                    target_arch = "aarch64",
                    target_arch = "x86",
                    target_arch = "x86_64",
                    all(feature = "hw-acceleration", target_arch = "riscv64")
                )))]
                for _ in 0..8 {
                    core::hint::spin_loop();
                }
                continue;
            }

            // Tier 3: Hardware standby — purely in user-space, no OS syscalls.
            // With hw-acceleration: WFE (AArch64) or umonitor/umwait (x86) power-save
            // while automatically waking when event_signal is written by signal_worker.
            // Without hw-acceleration: continued spinning; workers stay hot.
            unsafe {
                #[cfg(all(feature = "hw-acceleration", target_arch = "aarch64"))]
                core::arch::asm!("wfe", options(nostack, preserves_flags));

                #[cfg(all(feature = "hw-acceleration", target_arch = "riscv64"))]
                core::arch::asm!("pause", options(nostack, preserves_flags));

                #[cfg(all(
                    feature = "hw-acceleration",
                    any(target_arch = "x86_64", target_arch = "x86")
                ))]
                {
                    // umonitor sets up a write-monitor on event_signal; umwait sleeps
                    // until event_signal is written (or timeout). Fully user-space (MWAIT C0.1).
                    // Acquire load before umonitor: syncs with signal_worker's Release write,
                    // ensuring all preceding mailbox stores are visible after wake.
                    let worker = &*scheduler.workers[current_core].get();
                    let signal_before = worker.event_signal.load(Ordering::Acquire);
                    let sig_ptr = &raw const worker.event_signal as *mut core::ffi::c_void;
                    let control = 1u32;
                    let timeout_low = 2_000_000u32;
                    let timeout_high = 0u32;
                    core::arch::asm!(
                        "umonitor {0}",
                        "cmp {1:e}, {2:e}",
                        "jne 2f",
                        "umwait {3:e}",
                        "2:",
                        in(reg) sig_ptr,
                        in(reg) signal_before,
                        in(reg) worker.event_signal.load(Ordering::Relaxed),
                        in(reg) control,
                        inout("eax") timeout_low => _,
                        inout("edx") timeout_high => _,
                        options(nostack, preserves_flags)
                    );
                }

                // After WFE (AArch64/RISC-V): Acquire fence ensures all remote stores
                // that triggered the SEV/write are visible for the poll below.
                // Acquire (DMB ISH) is sufficient — SeqCst (DSB ISH+ISB) is overkill.
                #[cfg(any(target_arch = "aarch64", target_arch = "riscv64"))]
                crate::sync::atomic::fence(Ordering::Acquire);

                // Without hw-acceleration there is no hardware block/monitor
                // primitive available, so this tier would otherwise just be
                // more `pause` — pure CPU-hogging with no way for the OS to
                // know this thread has nothing to do. Under
                // `cooperative-yield`, hand the core back voluntarily
                // (`sched_yield`/`SwitchToThread`) once we're deep enough
                // into backoff that low-latency spinning has already failed;
                // this is what lets other runnable threads (a benchmark
                // harness's own thread pool, an async runtime running
                // alongside dtact, etc.) actually get scheduled promptly
                // instead of waiting for involuntary OS preemption, which
                // can stack up to 100ms+ under heavy thread oversubscription.
                #[cfg(all(not(feature = "hw-acceleration"), feature = "cooperative-yield"))]
                std::thread::yield_now();

                #[cfg(all(not(feature = "hw-acceleration"), not(feature = "cooperative-yield")))]
                for _ in 0..16 {
                    core::hint::spin_loop();
                }
            }

            scheduler.poll_mailboxes(current_core);
        }
    }
}

#[cfg(test)]
mod layout_tests {
    use super::Worker;
    #[test]
    fn worker_cache_line_layout_unchanged() {
        assert_eq!(core::mem::align_of::<Worker>(), 64);
        // Line 0 + Line 1 fixed-size prefix (before the HugeBuffer/Vec tail)
        // must still be exactly 128 bytes.
        let offset_of_local_queue = core::mem::offset_of!(Worker, local_queue);
        assert_eq!(offset_of_local_queue, 128, "cache-line layout drifted");
    }
}

#[cfg(test)]
mod load_scale_tests {
    use super::{
        LOAD_SCALE_REFERENCE_N, LOAD_SCALE_REFERENCE_SHIFT, LOAD_SCALE_SHIFT_MIN,
        load_scale_shift_for,
    };

    #[test]
    fn reference_n_reproduces_original_fixed_shift() {
        assert_eq!(
            load_scale_shift_for(LOAD_SCALE_REFERENCE_N),
            LOAD_SCALE_REFERENCE_SHIFT
        );
    }

    #[test]
    fn shift_shrinks_as_worker_count_grows() {
        let n8 = load_scale_shift_for(8);
        let n16 = load_scale_shift_for(16);
        let n32 = load_scale_shift_for(32);
        let n64 = load_scale_shift_for(64);
        assert!(n8 >= n16 && n16 >= n32 && n32 >= n64);
        // Doubling N should shave exactly one bit off the shift (both are
        // powers of two here), until the floor clamp takes over.
        assert_eq!(n8 - n16, 1);
        assert_eq!(n16 - n32, 1);
        assert_eq!(n32 - n64, 1);
    }

    #[test]
    fn shift_grows_for_worker_counts_below_reference() {
        assert!(load_scale_shift_for(4) > load_scale_shift_for(8));
        assert!(load_scale_shift_for(1) > load_scale_shift_for(4));
    }

    #[test]
    fn shift_stays_within_clamped_bounds_at_extreme_n() {
        assert_eq!(load_scale_shift_for(1_000_000), LOAD_SCALE_SHIFT_MIN);
        // The formula's own ceiling (`LOAD_SCALE_REFERENCE_SHIFT +
        // ceil_log2(LOAD_SCALE_REFERENCE_N)` at the degenerate N=1 case)
        // is 16, below `LOAD_SCALE_SHIFT_MAX` (17) — the max clamp is a
        // defensive margin for future formula changes, not something this
        // formula's current shape ever actually reaches.
        assert_eq!(load_scale_shift_for(1), 16);
    }
}
