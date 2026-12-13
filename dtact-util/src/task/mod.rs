//! Async task utilities: cooperative yielding and lock-free task tracking,
//! mirroring `tokio::task::yield_now` and `tokio_util::task::TaskTracker`.

use crate::sync::wait_queue::WaitQueue;
use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::task::{Context, Poll};

/// Future returned by [`yield_now`].
pub struct YieldNow {
    yielded: bool,
}

impl Future for YieldNow {
    type Output = ();

    #[inline]
    fn poll(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<()> {
        if self.yielded {
            Poll::Ready(())
        } else {
            self.yielded = true;
            cx.waker().wake_by_ref();
            Poll::Pending
        }
    }
}

/// Cooperatively yield execution back to the async executor, allowing other
/// tasks to run before this task is polled again.
#[must_use]
#[inline]
pub const fn yield_now() -> YieldNow {
    YieldNow { yielded: false }
}

#[repr(align(64))]
struct TrackerInner {
    tasks: AtomicUsize,
    closed: AtomicBool,
    wait: WaitQueue,
}

impl TrackerInner {
    const fn new() -> Self {
        Self {
            tasks: AtomicUsize::new(0),
            closed: AtomicBool::new(false),
            wait: WaitQueue::new(),
        }
    }

    #[inline]
    fn is_done(&self) -> bool {
        self.closed.load(Ordering::Acquire) && self.tasks.load(Ordering::Acquire) == 0
    }
}

/// Lock-free tracker for a dynamic set of in-flight tasks/futures.
///
/// Tasks are registered with [`Self::token`] or [`Self::track_future`], and
/// [`Self::wait`] resolves once the tracker is [`Self::close`]d and all
/// tracked tasks have completed.
#[derive(Clone)]
pub struct TaskTracker {
    inner: Arc<TrackerInner>,
}

impl Default for TaskTracker {
    fn default() -> Self {
        Self::new()
    }
}

impl std::fmt::Debug for TaskTracker {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TaskTracker")
            .field("len", &self.len())
            .field("is_closed", &self.is_closed())
            .finish()
    }
}

impl TaskTracker {
    /// Create a new, open [`TaskTracker`] with zero tracked tasks.
    #[must_use]
    pub fn new() -> Self {
        Self {
            inner: Arc::new(TrackerInner::new()),
        }
    }

    /// Close the tracker, allowing [`Self::wait`] to complete once all
    /// currently tracked tasks finish. Returns `true` if this call
    /// transitioned the tracker from open to closed.
    #[allow(clippy::must_use_candidate)]
    #[inline]
    pub fn close(&self) -> bool {
        let was_closed = self.inner.closed.swap(true, Ordering::AcqRel);
        if !was_closed && self.inner.tasks.load(Ordering::Acquire) == 0 {
            self.inner.wait.wake_all();
        }
        !was_closed
    }

    /// Re-open a closed tracker. Returns `true` if this call transitioned
    /// the tracker from closed to open.
    #[allow(clippy::must_use_candidate)]
    #[inline]
    pub fn reopen(&self) -> bool {
        self.inner.closed.swap(false, Ordering::AcqRel)
    }

    /// Returns `true` if the tracker is currently closed.
    #[must_use]
    #[inline(always)]
    pub fn is_closed(&self) -> bool {
        self.inner.closed.load(Ordering::Acquire)
    }

    /// Returns the number of currently tracked tasks.
    #[must_use]
    #[inline(always)]
    pub fn len(&self) -> usize {
        self.inner.tasks.load(Ordering::Acquire)
    }

    /// Returns `true` if zero tasks are currently tracked.
    #[must_use]
    #[inline(always)]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Acquire a [`TaskTrackerToken`] that keeps this tracker non-empty
    /// until the token is dropped.
    #[must_use]
    #[inline]
    pub fn token(&self) -> TaskTrackerToken {
        self.inner.tasks.fetch_add(1, Ordering::AcqRel);
        TaskTrackerToken {
            inner: self.inner.clone(),
        }
    }

    /// Wrap `future` with a [`TaskTrackerToken`] so it is counted as tracked
    /// until the returned future completes or is dropped.
    #[inline]
    pub fn track_future<F: Future>(&self, future: F) -> impl Future<Output = F::Output> {
        let token = self.token();
        async move {
            let _token = token;
            future.await
        }
    }

    /// Return a future that completes once this tracker is closed and all
    /// tracked tasks have completed.
    #[must_use]
    pub const fn wait(&self) -> TaskTrackerWaitFuture<'_> {
        TaskTrackerWaitFuture { tracker: self }
    }
}

/// RAII token keeping a [`TaskTracker`] active until dropped.
pub struct TaskTrackerToken {
    inner: Arc<TrackerInner>,
}

impl Clone for TaskTrackerToken {
    #[inline]
    fn clone(&self) -> Self {
        self.inner.tasks.fetch_add(1, Ordering::AcqRel);
        Self {
            inner: self.inner.clone(),
        }
    }
}

impl Drop for TaskTrackerToken {
    #[inline]
    fn drop(&mut self) {
        if self.inner.tasks.fetch_sub(1, Ordering::AcqRel) == 1
            && self.inner.closed.load(Ordering::Acquire)
        {
            self.inner.wait.wake_all();
        }
    }
}

/// Future returned by [`TaskTracker::wait`].
pub struct TaskTrackerWaitFuture<'a> {
    tracker: &'a TaskTracker,
}

impl Future for TaskTrackerWaitFuture<'_> {
    type Output = ();

    #[inline]
    fn poll(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<()> {
        if self.tracker.inner.is_done() {
            return Poll::Ready(());
        }
        let reg = self.tracker.inner.wait.register(cx.waker());
        if self.tracker.inner.is_done() {
            self.tracker.inner.wait.cancel(reg);
            return Poll::Ready(());
        }
        Poll::Pending
    }
}
