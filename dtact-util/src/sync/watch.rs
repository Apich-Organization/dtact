//! Single-value "latest state" broadcast — every [`Receiver`] always sees
//! the most recently sent value, never a backlog of every value sent
//! (unlike [`super::broadcast`]).
//!
//! Lock-free implementation: `Shared` holds an `Arc<T>` protected by a
//! single-word atomic reader-pin/writer-bit (`state`). Readers clone the
//! `Arc<T>` in two atomic operations and immediately release the pin, so
//! long-lived [`Ref`] guards never block writers.

use super::wait_queue::WaitQueue;
use std::cell::UnsafeCell;
use std::marker::PhantomData;
use std::ops::Deref;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::task::{Context, Poll};

const WRITING_BIT: u64 = 1u64 << 63;

#[repr(align(64))]
struct Shared<T> {
    /// `WRITING_BIT` while a writer swaps `value`, otherwise active `read_arc` count.
    state: AtomicU64,
    value: UnsafeCell<Arc<T>>,
    /// Bumped on every `send`; a `Receiver` compares this against the
    /// version it last observed to know whether the value has changed
    /// since its last `changed()`/construction.
    version: AtomicU64,
    sender_count: AtomicUsize,
    receiver_count: AtomicUsize,
    wait: WaitQueue,
    closed_wait: WaitQueue,
}

unsafe impl<T: Send + Sync> Send for Shared<T> {}
unsafe impl<T: Send + Sync> Sync for Shared<T> {}

impl<T> Shared<T> {
    #[inline(always)]
    fn read_arc(&self) -> Arc<T> {
        loop {
            let st = self.state.load(Ordering::Relaxed);
            if st & WRITING_BIT != 0 {
                core::hint::spin_loop();
                continue;
            }
            if self
                .state
                .compare_exchange_weak(st, st.wrapping_add(1), Ordering::Acquire, Ordering::Relaxed)
                .is_ok()
            {
                break;
            }
        }
        // SAFETY: we hold a reader pin in `state`, preventing any writer from
        // replacing or dropping `value`. `Arc::clone` cannot panic.
        let arc = unsafe { (*self.value.get()).clone() };
        self.state.fetch_sub(1, Ordering::Release);
        arc
    }

    #[inline(always)]
    fn swap_arc(&self, new_arc: Arc<T>) -> Arc<T> {
        while self
            .state
            .compare_exchange_weak(0, WRITING_BIT, Ordering::Acquire, Ordering::Relaxed)
            .is_err()
        {
            core::hint::spin_loop();
        }
        // SAFETY: `WRITING_BIT` is exclusive; no reader or other writer is
        // touching `value`.
        let old = unsafe { std::mem::replace(&mut *self.value.get(), new_arc) };
        self.state.store(0, Ordering::Release);
        old
    }
}

/// Borrowed reference to the current value in a [`watch`](self) channel.
///
/// Holds an `Arc<T>` snapshot rather than a lock guard, so holding a `Ref`
/// never blocks [`Sender::send`].
pub struct Ref<'a, T> {
    inner: Arc<T>,
    _marker: PhantomData<&'a T>,
}

impl<T> Deref for Ref<'_, T> {
    type Target = T;

    #[inline(always)]
    fn deref(&self) -> &T {
        &self.inner
    }
}

/// Create a watch channel seeded with `init`.
#[must_use]
#[inline]
pub fn channel<T>(init: T) -> (Sender<T>, Receiver<T>) {
    let shared = Arc::new(Shared {
        state: AtomicU64::new(0),
        value: UnsafeCell::new(Arc::new(init)),
        version: AtomicU64::new(0),
        sender_count: AtomicUsize::new(1),
        receiver_count: AtomicUsize::new(1),
        wait: WaitQueue::new(),
        closed_wait: WaitQueue::new(),
    });
    let receiver = Receiver {
        shared: shared.clone(),
        seen_version: 0,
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
            // Deliberately does NOT bump `version` — closing isn't a
            // value change, and `poll_changed` checks `is_closed()` only
            // *after* `try_observe_change()` finds nothing new.
            self.shared.wait.wake_all();
        }
    }
}

impl<T> Sender<T> {
    /// Replace the current value with `value`, notifying every receiver.
    #[inline(always)]
    pub fn send(&self, value: T) {
        drop(self.shared.swap_arc(Arc::new(value)));
        self.shared.version.fetch_add(1, Ordering::Release);
        self.shared.wait.wake_all();
    }

    /// Replace the current value with `value`, returning the previous value
    /// (cloned if a [`Ref`] is still holding a snapshot of it).
    #[inline]
    pub fn send_replace(&self, value: T) -> T
    where
        T: Clone,
    {
        let old_arc = self.shared.swap_arc(Arc::new(value));
        self.shared.version.fetch_add(1, Ordering::Release);
        self.shared.wait.wake_all();
        Arc::unwrap_or_clone(old_arc)
    }

    /// Modify the current value in place via `f`, notifying every receiver.
    #[inline]
    pub fn send_modify(&self, f: impl FnOnce(&mut T))
    where
        T: Clone,
    {
        let mut current = (*self.shared.read_arc()).clone();
        f(&mut current);
        drop(self.shared.swap_arc(Arc::new(current)));
        self.shared.version.fetch_add(1, Ordering::Release);
        self.shared.wait.wake_all();
    }

    /// A read-only snapshot of the current value.
    #[must_use]
    #[inline(always)]
    pub fn borrow(&self) -> Ref<'_, T> {
        Ref {
            inner: self.shared.read_arc(),
            _marker: PhantomData,
        }
    }

    /// Create a new [`Receiver`] subscribed to this channel.
    #[must_use]
    #[inline]
    pub fn subscribe(&self) -> Receiver<T> {
        self.shared.receiver_count.fetch_add(1, Ordering::AcqRel);
        let seen_version = self.shared.version.load(Ordering::Acquire);
        Receiver {
            shared: self.shared.clone(),
            seen_version,
        }
    }

    /// Current number of live receivers.
    #[must_use]
    #[inline(always)]
    pub fn receiver_count(&self) -> usize {
        self.shared.receiver_count.load(Ordering::Acquire)
    }

    /// `true` once every [`Receiver`] has been dropped.
    #[must_use]
    #[inline(always)]
    pub fn is_closed(&self) -> bool {
        self.shared.receiver_count.load(Ordering::Acquire) == 0
    }

    /// Completes when every [`Receiver`] has been dropped.
    #[allow(clippy::future_not_send)]
    #[inline]
    pub async fn closed(&self) {
        std::future::poll_fn(|cx| {
            if self.is_closed() {
                return Poll::Ready(());
            }
            let token = self.shared.closed_wait.register(cx.waker());
            if self.is_closed() {
                self.shared.closed_wait.cancel(token);
                return Poll::Ready(());
            }
            Poll::Pending
        })
        .await;
    }
}

/// The receiving half of a [`channel`].
///
/// [`Clone`]-able — each clone tracks its own "last seen version"
/// independently, so every receiver (original and clones) sees every
/// value change via its own [`changed`](Self::changed) calls.
pub struct Receiver<T> {
    shared: Arc<Shared<T>>,
    seen_version: u64,
}

impl<T> Clone for Receiver<T> {
    #[inline(always)]
    fn clone(&self) -> Self {
        self.shared.receiver_count.fetch_add(1, Ordering::AcqRel);
        Self {
            shared: self.shared.clone(),
            seen_version: self.seen_version,
        }
    }
}

impl<T> Drop for Receiver<T> {
    #[inline(always)]
    fn drop(&mut self) {
        if self.shared.receiver_count.fetch_sub(1, Ordering::AcqRel) == 1 {
            self.shared.closed_wait.wake_all();
        }
    }
}

impl<T: Send + Sync> Receiver<T> {
    /// Wait until the value has changed since the last time this
    /// receiver observed it (via construction or a previous
    /// `changed()`/`borrow_and_update()`), then mark it seen.
    ///
    /// # Errors
    /// Returns [`RecvError`] once every [`Sender`] has been dropped and
    /// there are no further changes to observe.
    #[inline(always)]
    pub async fn changed(&mut self) -> Result<(), RecvError> {
        std::future::poll_fn(|cx| self.poll_changed(cx)).await
    }

    /// Wait until the value satisfies `predicate`, returning a [`Ref`] to it.
    ///
    /// # Errors
    /// Returns [`RecvError`] if all [`Sender`]s are dropped before `predicate`
    /// returns `true`.
    #[inline]
    pub async fn wait_for(
        &mut self,
        mut predicate: impl FnMut(&T) -> bool,
    ) -> Result<Ref<'_, T>, RecvError> {
        loop {
            {
                let current = self.borrow_and_update();
                if predicate(&current) {
                    return Ok(Ref {
                        inner: current.inner,
                        _marker: PhantomData,
                    });
                }
            }
            self.changed().await?;
        }
    }
}

impl<T> Receiver<T> {
    /// A read-only snapshot of the current value. Does not mark it as
    /// "seen" — a subsequent [`changed`](Self::changed) still resolves
    /// immediately if the value changed before this call.
    #[must_use]
    #[inline(always)]
    pub fn borrow(&self) -> Ref<'_, T> {
        Ref {
            inner: self.shared.read_arc(),
            _marker: PhantomData,
        }
    }

    /// Like [`borrow`](Self::borrow), but also marks the current value as
    /// seen — a subsequent [`changed`](Self::changed) only resolves on a
    /// value sent *after* this call.
    #[must_use]
    #[inline(always)]
    pub fn borrow_and_update(&mut self) -> Ref<'_, T> {
        self.seen_version = self.shared.version.load(Ordering::Acquire);
        self.borrow()
    }

    /// Returns `Ok(true)` if the value has changed since last observed,
    /// `Ok(false)` if not, or `Err(RecvError)` if all senders have dropped
    /// with no unseen change.
    ///
    /// # Errors
    /// Returns [`RecvError`] if every [`Sender`] was dropped and there is no
    /// unseen value.
    #[inline]
    pub fn has_changed(&self) -> Result<bool, RecvError> {
        if self.shared.version.load(Ordering::Acquire) != self.seen_version {
            Ok(true)
        } else if self.is_closed() {
            Err(RecvError)
        } else {
            Ok(false)
        }
    }

    /// Mark the current value as unseen so the next [`Self::changed`]
    /// resolves immediately.
    #[inline(always)]
    pub fn mark_changed(&mut self) {
        self.seen_version = self.shared.version.load(Ordering::Acquire).wrapping_sub(1);
    }

    /// Mark the current value as seen so [`Self::changed`] will wait for a
    /// future update.
    #[inline(always)]
    pub fn mark_unchanged(&mut self) {
        self.seen_version = self.shared.version.load(Ordering::Acquire);
    }

    #[inline]
    fn poll_changed(&mut self, cx: &Context<'_>) -> Poll<Result<(), RecvError>> {
        if self.try_observe_change() {
            return Poll::Ready(Ok(()));
        }
        if self.is_closed() {
            return Poll::Ready(if self.try_observe_change() {
                Ok(())
            } else {
                Err(RecvError)
            });
        }
        let token = self.shared.wait.register(cx.waker());
        if self.try_observe_change() {
            self.shared.wait.cancel(token);
            return Poll::Ready(Ok(()));
        }
        if self.is_closed() {
            let result = if self.try_observe_change() {
                Ok(())
            } else {
                Err(RecvError)
            };
            self.shared.wait.cancel(token);
            return Poll::Ready(result);
        }
        Poll::Pending
    }

    #[inline(always)]
    fn try_observe_change(&mut self) -> bool {
        let current = self.shared.version.load(Ordering::Acquire);
        if current == self.seen_version {
            false
        } else {
            self.seen_version = current;
            true
        }
    }

    #[inline(always)]
    fn is_closed(&self) -> bool {
        self.shared.sender_count.load(Ordering::Acquire) == 0
    }
}

/// Error returned by [`Receiver::changed`] once every [`Sender`] has been
/// dropped.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RecvError;

impl std::fmt::Display for RecvError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("channel closed: every sender dropped")
    }
}

impl std::error::Error for RecvError {}
