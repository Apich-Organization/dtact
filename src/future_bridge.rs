#![allow(unsafe_code)]

use crate::sync::atomic::Ordering;
use core::future::Future;
use core::pin::Pin;
use core::task::{Context, Poll, RawWaker, RawWakerVTable, Waker};

use crate::memory_management::{FiberContext, FiberStatus};

/// Panic payload used to unwind a fiber in response to [`crate::api::cancel`].
///
/// A unique, zero-sized marker type rather than a `String`/`&str` payload
/// (what an ordinary `panic!()` produces) so [`crate::api::fiber_entry_point`]
/// can distinguish "cancelled" from "genuinely panicked" by downcasting,
/// with no risk of a real panic message accidentally matching.
pub(crate) struct DtaCancellation;

/// `VTable` for the Zero-Cost Dtact Waker.
///
/// This waker bypasses the standard `Arc` reference counting overhead by
/// pinning wakes directly to the arena-managed `FiberContext`. Since the
/// context is persistent until the fiber terminates, the waker pointer
/// is always valid.
static DTACT_WAKER_VTABLE: RawWakerVTable =
    RawWakerVTable::new(clone_waker, wake_impl, wake_by_ref_impl, drop_waker);

#[inline(always)]
unsafe fn clone_waker(data: *const ()) -> RawWaker {
    RawWaker::new(data, &DTACT_WAKER_VTABLE)
}

#[inline(always)]
unsafe fn wake_impl(data: *const ()) {
    unsafe { wake_by_ref_impl(data) }
}

#[inline(always)]
unsafe fn wake_by_ref_impl(data: *const ()) {
    let ctx = unsafe { &*data.cast::<FiberContext>() };

    // `try_notify` leaves `state` alone if this fiber has already
    // terminated (this exact `Waker` firing late, after its fiber moved
    // on, is a normal, expected occurrence, not a bug in the caller) —
    // see its doc comment for why an unconditional swap here previously
    // corrupted terminal state and hung joiners forever.
    if ctx.try_notify() {
        // The fiber was fully suspended and yielded. We can safely enqueue it
        // for migration to any worker.
        crate::wake_fiber(ctx.origin_core as usize, ctx.fiber_index);
    }
    // If the previous state was Suspending or Running, the local worker
    // will handle the re-enqueue when it resumes from the context switch.
}

#[inline(always)]
const unsafe fn drop_waker(_data: *const ()) {
    // No-op. The FiberContext is persistently managed by the lock-free ContextPool.
}

/// The Trampoline: Assembly Switch.
///
/// Suspends the current fiber natively, saving its state and returning
/// execution to the scheduler's dispatch loop.
#[inline(always)]
unsafe fn dtact_asm_fiber_suspend(ctx: *mut FiberContext) {
    unsafe {
        ((*ctx).switch_fn)(&raw mut (*ctx).regs, &raw const (*ctx).executor_regs);
    };
}

thread_local! {
    /// Tracks the active executing fiber on the current hardware thread.
    pub(crate) static CURRENT_FIBER: core::cell::Cell<*mut FiberContext> = const { core::cell::Cell::new(core::ptr::null_mut()) };
    /// Tracks the index of the worker executing on this thread.
    pub(crate) static CURRENT_WORKER_ID: core::cell::Cell<usize> = const { core::cell::Cell::new(usize::MAX) };
    /// Cached OS thread ID for the calling thread, avoiding repeated OS/TEB calls in `wait()`.
    static CURRENT_OS_TID: core::cell::Cell<u64> = const { core::cell::Cell::new(0) };
}

#[inline(always)]
fn cached_thread_id() -> u64 {
    let tid = CURRENT_OS_TID.with(core::cell::Cell::get);
    if tid != 0 {
        return tid;
    }
    core::hint::cold_path();
    let fresh = crate::utils::get_thread_id();
    CURRENT_OS_TID.with(|c| c.set(fresh));
    fresh
}

/// Test-only hook: sets `CURRENT_WORKER_ID` for the calling thread.
///
/// `CURRENT_WORKER_ID` is `pub(crate)` (only ever meant to be set by a real
/// worker's dispatch loop, `DtaScheduler::run_worker_static`), which is
/// exactly right for production but leaves external test binaries
/// (`tests/loom_test.rs`, `tests/concurrency.rs`) with no way to exercise
/// `ContextPool`'s per-worker batch-cache fast path
/// (`src/memory_management.rs`), which keys its cache slot off this value.
/// This tiny doc-hidden function is the deliberately narrow escape hatch
/// for that — not part of the crate's public API surface.
#[doc(hidden)]
pub fn __set_current_worker_id_for_test(id: usize) {
    CURRENT_WORKER_ID.with(|c| c.set(id));
}

/// The core execution bridge between Rust Futures and Dtact Fibers.
///
/// This function executes a future on the fiber's stack. If the future yields
/// (returns `Poll::Pending`), this function enters an adaptive spin loop
/// before natively suspending the fiber if the task remains unresolved.
///
/// ## Features
/// - **Zero-Cost Waking**: Uses a direct pointer to `FiberContext` instead of `Arc`.
/// - **Adaptive Spinning**: Dynamically adjusts spinning duration based on
///   historical resolution latency.
/// - **Thread-Migration Guard**: Detects and panics if the OS migrates the
///   fiber's thread while it's executing a stack-pinned future.
///
/// # Panics
/// - Panics if called outside of a DTA-V3 Fiber context.
/// - Panics if illegal OS thread migration is detected, as it would violate stack-pinned invariants.
#[inline(always)]
pub fn wait<F: Future>(mut fut: F) -> F::Output {
    let ctx_ptr = CURRENT_FIBER.with(std::cell::Cell::get);
    assert!(
        !ctx_ptr.is_null(),
        "dtact::wait() invoked outside of a DTA-V3 Fiber Execution Context. Thread migration forbidden."
    );

    let ctx = unsafe { &mut *ctx_ptr };

    // Thread Migration Guard
    let tid = cached_thread_id();
    if ctx.last_os_thread_id == 0 {
        ctx.last_os_thread_id = tid;
    } else if ctx.last_os_thread_id != tid {
        panic!(
            "DTA-V3 Critical: Illegal OS Thread Migration detected for Fiber {}. Stack-pinned invariants violated.",
            ctx.fiber_index
        );
    }

    let _ = ctx;
    let _ = tid;

    // Pin the future to the local fiber stack footprint safely.
    let fut_pinned = unsafe { Pin::new_unchecked(&mut fut) };
    wait_pinned(fut_pinned)
}

/// Drives a pinned future to completion within the current fiber context.
#[doc(hidden)]
#[inline(always)]
pub fn wait_pinned<F: Future>(mut fut_pinned: Pin<&mut F>) -> F::Output {
    let ctx_ptr = CURRENT_FIBER.with(std::cell::Cell::get);
    let ctx = unsafe { &mut *ctx_ptr };

    // Construct the Lock-Free, Zero-Cost Waker
    let raw_waker = RawWaker::new(ctx_ptr as *const (), &DTACT_WAKER_VTABLE);
    let waker = unsafe { Waker::from_raw(raw_waker) };
    let mut cx = Context::from_waker(&waker);

    loop {
        // Transition to Running, clearing any pending Notified state.
        //
        // Use a load(Acquire) + conditional store(Release) instead of an
        // unconditional swap(AcqRel). In the common case — re-entering the
        // loop after a failed suspension CAS where state is already Running —
        // this saves a costly atomic RMW (compare-and-swap on x86, ldar+stlr
        // pair on AArch64) and replaces it with a single Acquire load.
        //
        // Safety: Only this fiber writes Running; wakers only write Notified.
        // The Acquire load synchronises with the waker's AcqRel swap so all
        // external writes before the waker fired are visible before we poll.
        // If a waker fires after our load but before the poll, the suspension
        // CAS below will fail (state == Notified), and we loop back to poll
        // again — correct by the standard Rust Future contract.
        let cur_state = ctx.state.load(Ordering::Acquire);
        if cur_state != FiberStatus::Running as u32 {
            ctx.state
                .store(FiberStatus::Running as u32, Ordering::Release);
        }

        // Cooperative cancellation check: every suspension/resumption of
        // this fiber passes through this loop, making it the single choke
        // point where `cancel()`'s flag can be observed, regardless of how
        // deep in user code the fiber's native call stack currently is. A
        // fiber that never suspends through a DTA primitive never reaches
        // here and is therefore never cancellable — cooperative, not
        // preemptive.
        //
        // Relaxed, not Acquire: this flag carries no payload for the
        // reader to synchronise with (unlike `state`, nothing else must be
        // visible "because" cancellation was observed) — worst case a
        // Relaxed read delays noticing by one extra suspend/resume cycle,
        // which this loop's own retry-every-time structure already
        // tolerates. `cancel()`'s store is Relaxed for the matching
        // reason on the writer side.
        if ctx.cancel_requested.load(Ordering::Relaxed) {
            // Cold: this flag is checked on every single iteration of this
            // hot loop, but is set for the overwhelming majority of
            // fibers' entire lifetimes — never. Hinting keeps the
            // not-cancelled fast path free of this branch's code in the
            // common case.
            core::hint::cold_path();
            std::panic::panic_any(DtaCancellation);
        }

        match fut_pinned.as_mut().poll(&mut cx) {
            Poll::Ready(output) => {
                // Task resolved! Reward the adaptive spin loop budget.
                ctx.adaptive_spin_count = (ctx.adaptive_spin_count + 1).min(200);
                ctx.spin_failure_count = ctx.spin_failure_count.saturating_sub(1);
                return output;
            }
            Poll::Pending => {
                let current_spin = ctx.adaptive_spin_count;
                let failure_count = ctx.spin_failure_count;

                // Adaptive Cooldown: Only spin if we haven't failed too many times recently.
                if failure_count < 10 {
                    for i in 0..current_spin {
                        core::hint::spin_loop();

                        // Sparse Polling: Reduce L1 pressure. i=0 always polls due to trailing_zeros.
                        if (i.trailing_zeros() >= 3 || i == current_spin - 1)
                            && let Poll::Ready(output) = fut_pinned.as_mut().poll(&mut cx)
                        {
                            ctx.adaptive_spin_count = (current_spin + 2).min(200);
                            ctx.spin_failure_count = failure_count.saturating_sub(1);
                            return output;
                        }
                    }
                }

                // Spin failed. Penalize budget and prepare for suspension.
                ctx.spin_failure_count = failure_count.saturating_add(1);
                ctx.adaptive_spin_count = current_spin.saturating_sub(5).max(5);

                // Try to transition to Suspending and natively switch to scheduler.
                // If it fails, it means a wake() occurred (state is Notified), so we skip suspension.
                if ctx
                    .state
                    .compare_exchange(
                        FiberStatus::Running as u32,
                        FiberStatus::Suspending as u32,
                        Ordering::Release,
                        Ordering::Acquire,
                    )
                    .is_ok()
                {
                    unsafe { dtact_asm_fiber_suspend(ctx_ptr) };

                    // `Safety2` fibers also verify their stack-overflow
                    // canary on every resumption, not just at termination:
                    // an overflow is then reported at the first suspension
                    // after it happened, while the fiber still has a chance
                    // to unwind cleanly, instead of only at the very end.
                    // `Safety0`/`Safety1` fibers skip this entirely — the
                    // check is a single predictable branch on a field the
                    // resume path already has in cache.
                    if matches!(
                        ctx.stack_safety,
                        crate::memory_management::SafetyLevel::Safety2
                    ) {
                        ctx.check_stack_guard();
                    }
                }
            }
        }
    }
}
