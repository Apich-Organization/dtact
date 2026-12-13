//! Hierarchical, lock-free cooperative cancellation token, mirroring
//! `tokio_util::sync::CancellationToken`.

use super::wait_queue::WaitQueue;
use crate::lockfree::MpmcStack;
use std::future::Future;
use std::pin::Pin;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Weak};
use std::task::{Context, Poll};

#[repr(align(64))]
struct Inner {
    cancelled: AtomicBool,
    wait: WaitQueue,
    children: MpmcStack<Weak<Self>>,
}

impl Inner {
    const fn new(cancelled: bool) -> Self {
        Self {
            cancelled: AtomicBool::new(cancelled),
            wait: WaitQueue::new(),
            children: MpmcStack::new(),
        }
    }

    fn cancel(&self) {
        if !self.cancelled.swap(true, Ordering::AcqRel) {
            self.wait.wake_all();
            for weak in self.children.drain_all() {
                if let Some(child) = weak.upgrade() {
                    child.cancel();
                }
            }
        }
    }
}

/// A lock-free token that can be used to signal cancellation across tasks
/// and hierarchical child tokens.
#[derive(Clone)]
pub struct CancellationToken {
    inner: Arc<Inner>,
}

impl Default for CancellationToken {
    fn default() -> Self {
        Self::new()
    }
}

impl std::fmt::Debug for CancellationToken {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CancellationToken")
            .field("is_cancelled", &self.is_cancelled())
            .finish()
    }
}

impl CancellationToken {
    /// Create a new, uncancelled [`CancellationToken`].
    #[must_use]
    pub fn new() -> Self {
        Self {
            inner: Arc::new(Inner::new(false)),
        }
    }

    /// Cancel this token and all child tokens created from it, waking any
    /// tasks awaiting [`Self::cancelled`].
    #[inline]
    pub fn cancel(&self) {
        self.inner.cancel();
    }

    /// Returns `true` if this token (or any ancestor) has been cancelled.
    #[must_use]
    #[inline(always)]
    pub fn is_cancelled(&self) -> bool {
        self.inner.cancelled.load(Ordering::Acquire)
    }

    /// Create a child token that will be cancelled automatically when `self`
    /// is cancelled, while cancelling the child does *not* cancel `self`.
    #[must_use]
    pub fn child_token(&self) -> Self {
        if self.is_cancelled() {
            return Self {
                inner: Arc::new(Inner::new(true)),
            };
        }
        let child = Arc::new(Inner::new(false));
        self.inner.children.push(Arc::downgrade(&child));
        // Re-check after pushing so a concurrent `self.cancel()` that
        // drained `children` right before our push isn't missed.
        if self.is_cancelled() {
            child.cancel();
        }
        Self { inner: child }
    }

    /// Return a future that completes once this token is cancelled.
    #[must_use]
    pub const fn cancelled(&self) -> WaitForCancellationFuture<'_> {
        WaitForCancellationFuture { token: self }
    }

    /// Wrap this token in a [`DropGuard`] that calls [`Self::cancel`] when
    /// dropped unless [`DropGuard::disarm`] is called.
    #[must_use]
    pub const fn drop_guard(self) -> DropGuard {
        DropGuard { token: Some(self) }
    }

    /// Run `fut` until it completes or this token is cancelled.
    ///
    /// Returns `Some(output)` if `fut` finishes first (even if the token was
    /// cancelled concurrently on the same poll), or `None` if cancelled before
    /// `fut` resolved.
    #[allow(clippy::future_not_send)]
    pub async fn run_until_cancelled<F: Future>(&self, fut: F) -> Option<F::Output> {
        let mut fut = std::pin::pin!(fut);
        let mut cancelled = std::pin::pin!(self.cancelled());
        std::future::poll_fn(|cx| {
            if let Poll::Ready(out) = fut.as_mut().poll(cx) {
                return Poll::Ready(Some(out));
            }
            if cancelled.as_mut().poll(cx).is_ready() {
                return Poll::Ready(None);
            }
            Poll::Pending
        })
        .await
    }
}

/// Future returned by [`CancellationToken::cancelled`].
pub struct WaitForCancellationFuture<'a> {
    token: &'a CancellationToken,
}

impl Future for WaitForCancellationFuture<'_> {
    type Output = ();

    #[inline]
    fn poll(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<()> {
        if self.token.is_cancelled() {
            return Poll::Ready(());
        }
        let reg = self.token.inner.wait.register(cx.waker());
        if self.token.is_cancelled() {
            self.token.inner.wait.cancel(reg);
            return Poll::Ready(());
        }
        Poll::Pending
    }
}

/// RAII guard that cancels a [`CancellationToken`] when dropped unless
/// [`DropGuard::disarm`] is called.
pub struct DropGuard {
    token: Option<CancellationToken>,
}

impl DropGuard {
    /// Disarm the guard, returning the inner [`CancellationToken`] without
    /// cancelling it.
    #[must_use]
    pub fn disarm(mut self) -> CancellationToken {
        self.token
            .take()
            .unwrap_or_else(|| unreachable!("DropGuard::token is only taken in disarm/drop"))
    }
}

impl Drop for DropGuard {
    fn drop(&mut self) {
        if let Some(token) = self.token.take() {
            token.cancel();
        }
    }
}
