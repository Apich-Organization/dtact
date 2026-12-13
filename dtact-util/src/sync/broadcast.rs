//! Multi-producer, multi-consumer broadcast channel.
//!
//! Pre-allocated, zero-allocation on the send path, and cache-friendly.
//! Eliminates hazard pointer linear scans entirely.

use super::wait_queue::WaitQueue;
use std::cell::UnsafeCell;
use std::mem::{DropGuard, MaybeUninit};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::task::{Context, Poll};

/// Bit 63 of `Slot::state` indicates a writer holds exclusive access to the slot.
const WRITING_BIT: u64 = 1u64 << 63;
/// Sentinel `seq` value for an uninitialized slot.
const SEQ_UNINIT: u64 = u64::MAX;
/// Sentinel `seq` value while a writer is actively overwriting a wrapped slot.
const SEQ_WRITING: u64 = u64::MAX - 1;

/// A single pre-allocated slot inside the contiguous ring buffer.
#[repr(align(64))]
struct Slot<T> {
    /// Tracks the absolute message sequence number (or `SEQ_UNINIT` / `SEQ_WRITING`).
    seq: AtomicU64,
    /// `WRITING_BIT` when a writer is overwriting this slot, otherwise active reader count.
    state: AtomicU64,
    /// The value is stored completely inline. Zero heap allocations.
    value: UnsafeCell<MaybeUninit<T>>,
}

unsafe impl<T: Send> Send for Slot<T> {}
unsafe impl<T: Sync> Sync for Slot<T> {}

impl<T> Slot<T> {
    const fn new() -> Self {
        Self {
            seq: AtomicU64::new(SEQ_UNINIT),
            state: AtomicU64::new(0),
            value: UnsafeCell::new(MaybeUninit::uninit()),
        }
    }
}

#[repr(align(64))]
struct Shared<T> {
    /// Contiguous, pre-allocated ring buffer. Zero heap allocations on the hot path.
    slots: Box<[Slot<T>]>,
    capacity: usize,
    mask: usize,
    next_seq: AtomicU64,
    sender_count: AtomicUsize,
    wait: WaitQueue,
}

impl<T> Shared<T> {
    #[inline(always)]
    const fn slot_index(&self, seq: u64) -> usize {
        let s = seq as usize;
        if self.mask != 0 {
            s & self.mask
        } else if self.capacity == 1 {
            0
        } else {
            s % self.capacity
        }
    }
}

unsafe impl<T: Send> Send for Shared<T> {}
unsafe impl<T: Sync> Sync for Shared<T> {}

/// Create a broadcast channel with a `capacity`-entry backlog.
#[must_use]
#[inline]
pub fn channel<T: Clone>(capacity: usize) -> (Sender<T>, Receiver<T>) {
    let capacity = capacity.max(1);
    let mask = if capacity.is_power_of_two() {
        capacity - 1
    } else {
        0
    };

    let slots = Vec::from_fn(capacity, |_| Slot::new());

    let shared = Arc::new(Shared {
        slots: slots.into_boxed_slice(),
        capacity,
        mask,
        next_seq: AtomicU64::new(0),
        sender_count: AtomicUsize::new(1),
        wait: WaitQueue::new(),
    });

    let receiver = Receiver {
        shared: shared.clone(),
        next_seq: 0,
    };

    (Sender { shared }, receiver)
}

/// The sending half of a [`channel`]. Cheaply [`Clone`]-able.
pub struct Sender<T> {
    shared: Arc<Shared<T>>,
}

impl<T> Clone for Sender<T> {
    #[inline(always)]
    fn clone(&self) -> Self {
        self.shared.sender_count.fetch_add(1, Ordering::AcqRel);
        Self {
            shared: self.shared.clone(),
        }
    }
}

impl<T> Drop for Sender<T> {
    #[inline(always)]
    fn drop(&mut self) {
        if self.shared.sender_count.fetch_sub(1, Ordering::AcqRel) == 1 {
            self.shared.wait.wake_all();
        }
    }
}

impl<T: Clone> Sender<T> {
    /// Broadcast `value` to every current and future receiver.
    ///
    /// Zero heap allocations. Purely atomic array coordination.
    ///
    /// # Errors
    ///
    /// Returns `SendError` if all downstream receivers have been dropped,
    /// leaving nobody left to consume the payload.
    #[inline(always)]
    pub fn send(&self, value: T) -> Result<(), SendError<T>> {
        if self.receiver_count() == 0 {
            return Err(SendError(value));
        }

        let seq = self.shared.next_seq.fetch_add(1, Ordering::AcqRel);
        let idx = self.shared.slot_index(seq);
        let slot = &self.shared.slots[idx];

        // Wait if a previous generation's writer is still publishing into this slot.
        let cap_u64 = self.shared.capacity as u64;
        let expected_prev = if seq < cap_u64 {
            SEQ_UNINIT
        } else {
            seq.wrapping_sub(cap_u64)
        };
        while slot.seq.load(Ordering::Acquire) != expected_prev {
            core::hint::spin_loop();
        }

        // Acquire exclusive write access on `slot.state`, waiting for any
        // concurrent `Receiver::try_recv_one` still cloning the old value.
        while slot
            .state
            .compare_exchange_weak(0, WRITING_BIT, Ordering::Acquire, Ordering::Relaxed)
            .is_err()
        {
            core::hint::spin_loop();
        }

        // Mark slot as transitioning so new readers see `SEQ_WRITING` and bail.
        slot.seq.store(SEQ_WRITING, Ordering::Release);

        // Write/Overwrite the element directly in place (Zero-alloc).
        unsafe {
            let ptr = slot.value.get();
            if seq >= cap_u64 {
                std::ptr::drop_in_place((*ptr).as_mut_ptr());
            }
            std::ptr::write((*ptr).as_mut_ptr(), value);
        }

        // Publish the final absolute sequence number and release the write lock.
        slot.seq.store(seq, Ordering::Release);
        slot.state.store(0, Ordering::Release);

        if self.shared.wait.has_waiters() {
            self.shared.wait.wake_all();
        }

        Ok(())
    }

    /// Create a new [`Receiver`] subscribed to messages sent *after* this call.
    #[must_use]
    #[inline]
    pub fn subscribe(&self) -> Receiver<T> {
        Receiver {
            shared: self.shared.clone(),
            next_seq: self.shared.next_seq.load(Ordering::Acquire),
        }
    }

    /// Current number of live receivers (a lower bound under concurrent
    /// clone/drop, same caveat `tokio`'s equivalent has).
    #[must_use]
    #[inline(always)]
    pub fn receiver_count(&self) -> usize {
        Arc::strong_count(&self.shared)
            .saturating_sub(self.shared.sender_count.load(Ordering::Acquire))
    }
}

/// The receiving half of a [`channel`].
pub struct Receiver<T> {
    shared: Arc<Shared<T>>,
    next_seq: u64,
}

#[allow(clippy::non_send_fields_in_send_ty)]
unsafe impl<T: Send> Send for Receiver<T> {}
unsafe impl<T: Send> Sync for Receiver<T> {}

impl<T> Clone for Receiver<T> {
    #[inline(always)]
    fn clone(&self) -> Self {
        Self {
            shared: self.shared.clone(),
            next_seq: self.next_seq,
        }
    }
}

impl<T: Clone> Receiver<T> {
    /// Receive the next value, waiting if none is available yet.
    ///
    /// # Errors
    /// Returns [`RecvError::Lagged`] (and advances past the gap) if this
    /// receiver fell behind the buffer's `capacity` since its last
    /// `recv()`, or [`RecvError::Closed`] once every [`Sender`] has been
    /// dropped and the backlog is drained.
    #[inline(always)]
    pub async fn recv(&mut self) -> Result<T, RecvError> {
        std::future::poll_fn(|cx| self.poll_recv(cx)).await
    }

    #[inline]
    fn poll_recv(&mut self, cx: &Context<'_>) -> Poll<Result<T, RecvError>> {
        if let Some(result) = self.try_recv_one() {
            return Poll::Ready(result);
        }
        if self.is_closed() {
            return Poll::Ready(self.try_recv_one().unwrap_or(Err(RecvError::Closed)));
        }
        let token = self.shared.wait.register(cx.waker());
        if let Some(result) = self.try_recv_one() {
            self.shared.wait.cancel(token);
            return Poll::Ready(result);
        }
        if self.is_closed() {
            let result = self.try_recv_one().unwrap_or(Err(RecvError::Closed));
            self.shared.wait.cancel(token);
            return Poll::Ready(result);
        }
        Poll::Pending
    }

    /// Attempt to receive the next value without waiting.
    ///
    /// # Errors
    /// Returns [`TryRecvError::Empty`] if no new message is buffered yet,
    /// [`TryRecvError::Lagged`] if this receiver fell behind, or
    /// [`TryRecvError::Closed`] if every [`Sender`] was dropped.
    #[inline]
    pub fn try_recv(&mut self) -> Result<T, TryRecvError> {
        if let Some(res) = self.try_recv_one() {
            return res.map_err(|e| match e {
                RecvError::Lagged(n) => TryRecvError::Lagged(n),
                RecvError::Closed => TryRecvError::Closed,
            });
        }
        if self.is_closed() {
            return match self.try_recv_one() {
                Some(Ok(v)) => Ok(v),
                Some(Err(RecvError::Lagged(n))) => Err(TryRecvError::Lagged(n)),
                Some(Err(RecvError::Closed)) | None => Err(TryRecvError::Closed),
            };
        }
        Err(TryRecvError::Empty)
    }

    /// Re-subscribe to the channel starting from the current tail, clearing
    /// any lag.
    #[must_use]
    #[inline]
    pub fn resubscribe(&self) -> Self {
        Self {
            shared: self.shared.clone(),
            next_seq: self.shared.next_seq.load(Ordering::Acquire),
        }
    }

    /// Approximate number of unread messages currently buffered for this receiver.
    #[must_use]
    #[inline(always)]
    pub fn len(&self) -> usize {
        let tail = self.shared.next_seq.load(Ordering::Acquire);
        let cap = self.shared.capacity as u64;
        let oldest = tail.saturating_sub(cap);
        let effective_next = self.next_seq.max(oldest);
        tail.saturating_sub(effective_next) as usize
    }

    /// Returns `true` if there are no unread messages for this receiver.
    #[must_use]
    #[inline(always)]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    #[inline]
    fn try_recv_one(&mut self) -> Option<Result<T, RecvError>> {
        let idx = self.shared.slot_index(self.next_seq);
        let slot = &self.shared.slots[idx];

        let slot_seq = slot.seq.load(Ordering::Acquire);

        // If the slot is uninitialized or currently being written to, bail immediately.
        if slot_seq == SEQ_UNINIT || slot_seq == SEQ_WRITING {
            return None;
        }

        match self.next_seq.cmp(&slot_seq) {
            std::cmp::Ordering::Equal => {
                // Pin a reader count in `slot.state` before reading `slot.value`
                // so a concurrent wrap-around writer cannot drop_in_place mid-clone.
                loop {
                    let st = slot.state.load(Ordering::Relaxed);
                    if st & WRITING_BIT != 0 {
                        // A writer already claimed this slot to overwrite it.
                        self.next_seq = self.next_seq.saturating_add(1);
                        return Some(Err(RecvError::Lagged(1)));
                    }
                    if slot
                        .state
                        .compare_exchange_weak(
                            st,
                            st.wrapping_add(1),
                            Ordering::Acquire,
                            Ordering::Relaxed,
                        )
                        .is_ok()
                    {
                        break;
                    }
                }

                let _reader_guard = DropGuard::new(&slot.state, |s| {
                    s.fetch_sub(1, Ordering::Release);
                });

                // Re-verify `slot.seq` after pinning reader count: if a writer
                // completed a wrap-around between our first `slot.seq` load and
                // acquiring the reader pin, advance past the lag.
                let actual_seq = slot.seq.load(Ordering::Acquire);
                if actual_seq != slot_seq {
                    if actual_seq == SEQ_WRITING || actual_seq == SEQ_UNINIT {
                        self.next_seq = self.next_seq.saturating_add(1);
                        return Some(Err(RecvError::Lagged(1)));
                    }
                    let skipped = actual_seq.saturating_sub(self.next_seq);
                    self.next_seq = actual_seq;
                    return Some(Err(RecvError::Lagged(skipped.max(1))));
                }

                // SAFETY: `slot_seq == self.next_seq` and we hold a reader pin in
                // `slot.state`, preventing any writer from dropping or overwriting `value`.
                let cloned_val = unsafe {
                    let ptr = slot.value.get();
                    (*ptr).assume_init_ref().clone()
                };

                self.next_seq = self.next_seq.saturating_add(1);
                Some(Ok(cloned_val))
            }
            std::cmp::Ordering::Less => {
                let skipped = slot_seq.saturating_sub(self.next_seq);
                self.next_seq = slot_seq;
                Some(Err(RecvError::Lagged(skipped)))
            }
            std::cmp::Ordering::Greater => {
                None // Sender hasn't caught up to this slot index yet
            }
        }
    }

    #[inline(always)]
    fn is_closed(&self) -> bool {
        self.shared.sender_count.load(Ordering::Acquire) == 0
    }
}

impl<T> Drop for Shared<T> {
    #[inline(always)]
    fn drop(&mut self) {
        let next_seq = self.next_seq.load(Ordering::Acquire);
        // Only drop slots that were actually written to
        let initialized_elements = next_seq.min(self.capacity as u64) as usize;
        for i in 0..initialized_elements {
            unsafe {
                let ptr = self.slots[i].value.get();
                std::ptr::drop_in_place((*ptr).as_mut_ptr());
            }
        }
    }
}

/// Error returned by [`Sender::send`] when there are no receivers to
/// deliver to. Carries the value back to the caller.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SendError<T>(pub T);

impl<T> std::fmt::Display for SendError<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("broadcast channel has no receivers")
    }
}

impl<T: std::fmt::Debug> std::error::Error for SendError<T> {}

/// Error returned by [`Receiver::recv`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RecvError {
    /// This receiver fell behind by the contained number of messages;
    /// they were overwritten before it could read them. The receiver has
    /// been fast-forwarded past the gap and will resume from the oldest
    /// still-buffered message on the next `recv()`.
    Lagged(u64),
    /// Every [`Sender`] has been dropped and the backlog is drained —
    /// no further values will ever arrive.
    Closed,
}

impl std::fmt::Display for RecvError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Lagged(n) => write!(f, "receiver lagged behind by {n} messages"),
            Self::Closed => f.write_str("channel closed: every sender dropped"),
        }
    }
}

impl std::error::Error for RecvError {}

/// Error returned by [`Receiver::try_recv`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TryRecvError {
    /// No new message is available yet.
    Empty,
    /// Every [`Sender`] has been dropped and the backlog is drained.
    Closed,
    /// This receiver fell behind by the contained number of messages.
    Lagged(u64),
}

impl std::fmt::Display for TryRecvError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Empty => f.write_str("channel empty"),
            Self::Closed => f.write_str("channel closed: every sender dropped"),
            Self::Lagged(n) => write!(f, "receiver lagged behind by {n} messages"),
        }
    }
}

impl std::error::Error for TryRecvError {}
