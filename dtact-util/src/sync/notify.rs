//! Single-slot wake-up notification, matching `tokio::sync::Notify`'s
//! semantics: a permit that survives a `notify_one()` arriving before
//! anyone is waiting, but `notify_waiters()` only reaches tasks already
//! parked at the moment it's called.

use super::wait_queue::WaitQueue;
use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::task::{Context, Poll};

/// A notification primitive commonly used to hand-wake another async
/// task/structure — e.g. signaling "state changed, go re-check" without a
/// full channel.
#[repr(align(64))]
pub struct Notify {
    /// A single-slot "permit": set by `notify_one()` when nothing was
    /// waiting, consumed by the very next `notified().await`.
    permit: AtomicBool,
    /// Bumped on every `notify_waiters()` so any `Notified` future that
    /// already started polling (or called `enable()`) observes the
    /// broadcast wakeup and completes without consuming `permit`.
    generation: AtomicU64,
    wait: WaitQueue,
}

impl Default for Notify {
    fn default() -> Self {
        Self::new()
    }
}

impl Notify {
    /// Create a `Notify` with no stored permit and no waiters.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            permit: AtomicBool::new(false),
            generation: AtomicU64::new(0),
            wait: WaitQueue::new(),
        }
    }

    /// Wake one waiting `notified().await`, or — if none is currently
    /// waiting — store a permit so the *next* `notified().await` returns
    /// immediately without waiting at all.
    #[inline(always)]
    pub fn notify_one(&self) {
        self.permit.store(true, Ordering::Release);
        self.wait.wake_one();
    }

    /// Wake every task currently waiting in `notified().await`. Does
    /// *not* store a permit — a task that calls `notified()` after this
    /// returns will wait for a future notification, not this one.
    #[inline(always)]
    pub fn notify_waiters(&self) {
        self.generation.fetch_add(1, Ordering::Release);
        self.wait.wake_all();
    }

    /// A future that resolves once this `Notify` is notified — either a
    /// stored permit is consumed immediately, or a future
    /// [`notify_one`](Self::notify_one)/[`notify_waiters`](Self::notify_waiters)
    /// wakes it.
    #[must_use]
    pub const fn notified(&self) -> Notified<'_> {
        Notified {
            notify: self,
            waiter_gen: None,
        }
    }

    /// Owned counterpart of [`Self::notified`], taking an `Arc<Self>` so the
    /// returned future is `'static`.
    #[must_use]
    pub const fn notified_owned(self: Arc<Self>) -> OwnedNotified {
        OwnedNotified {
            notify: self,
            waiter_gen: None,
        }
    }
}

#[inline(always)]
fn poll_notify(notify: &Notify, waiter_gen: &mut Option<u64>, cx: &Context<'_>) -> Poll<()> {
    if let Some(g) = *waiter_gen
        && notify.generation.load(Ordering::Acquire) != g
    {
        return Poll::Ready(());
    }
    if notify
        .permit
        .compare_exchange(true, false, Ordering::Acquire, Ordering::Relaxed)
        .is_ok()
    {
        return Poll::Ready(());
    }
    let g = *waiter_gen.get_or_insert_with(|| notify.generation.load(Ordering::Acquire));
    let token = notify.wait.register(cx.waker());
    if notify.generation.load(Ordering::Acquire) != g {
        notify.wait.cancel(token);
        return Poll::Ready(());
    }
    if notify
        .permit
        .compare_exchange(true, false, Ordering::Acquire, Ordering::Relaxed)
        .is_ok()
    {
        notify.wait.cancel(token);
        return Poll::Ready(());
    }
    Poll::Pending
}

/// Future returned by [`Notify::notified`].
pub struct Notified<'a> {
    notify: &'a Notify,
    waiter_gen: Option<u64>,
}

impl Notified<'_> {
    /// Eagerly register this future for [`Notify::notify_waiters`] before
    /// its first `.await` poll. Returns `true` if a notification is already
    /// available (in which case it has been consumed).
    #[must_use]
    pub fn enable(mut self: Pin<&mut Self>) -> bool {
        if let Some(g) = self.waiter_gen
            && self.notify.generation.load(Ordering::Acquire) != g
        {
            return true;
        }
        if self
            .notify
            .permit
            .compare_exchange(true, false, Ordering::Acquire, Ordering::Relaxed)
            .is_ok()
        {
            return true;
        }
        let generation = self.notify.generation.load(Ordering::Acquire);
        self.waiter_gen.get_or_insert(generation);
        false
    }
}

impl Future for Notified<'_> {
    type Output = ();

    #[inline(always)]
    fn poll(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<()> {
        let notify = self.notify;
        poll_notify(notify, &mut self.waiter_gen, cx)
    }
}

/// Owned future returned by [`Notify::notified_owned`].
pub struct OwnedNotified {
    notify: Arc<Notify>,
    waiter_gen: Option<u64>,
}

impl OwnedNotified {
    /// Eagerly register this future for [`Notify::notify_waiters`] before
    /// its first `.await` poll. Returns `true` if a notification is already
    /// available (in which case it has been consumed).
    #[must_use]
    pub fn enable(mut self: Pin<&mut Self>) -> bool {
        if let Some(g) = self.waiter_gen
            && self.notify.generation.load(Ordering::Acquire) != g
        {
            return true;
        }
        if self
            .notify
            .permit
            .compare_exchange(true, false, Ordering::Acquire, Ordering::Relaxed)
            .is_ok()
        {
            return true;
        }
        let generation = self.notify.generation.load(Ordering::Acquire);
        self.waiter_gen.get_or_insert(generation);
        false
    }
}

impl Future for OwnedNotified {
    type Output = ();

    #[inline(always)]
    fn poll(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<()> {
        let this = &mut *self;
        poll_notify(&this.notify, &mut this.waiter_gen, cx)
    }
}
