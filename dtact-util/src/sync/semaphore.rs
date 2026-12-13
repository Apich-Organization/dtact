//! Counting semaphore — the usual building block for concurrency limits
//! (e.g. capping in-flight connections/requests).

use super::wait_queue::WaitQueue;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::task::{Context, Poll};

/// A counting semaphore: `.acquire().await` waits (without blocking the
/// OS thread) until a permit is available, then holds it until the
/// returned [`SemaphorePermit`] is dropped.
#[repr(align(64))]
pub struct Semaphore {
    permits: AtomicUsize,
    closed: AtomicBool,
    wait: WaitQueue,
}

impl Semaphore {
    /// Create a semaphore with `permits` available immediately.
    #[must_use]
    pub const fn new(permits: usize) -> Self {
        Self {
            permits: AtomicUsize::new(permits),
            closed: AtomicBool::new(false),
            wait: WaitQueue::new(),
        }
    }

    /// Current number of permits available for immediate acquisition.
    #[must_use]
    #[inline(always)]
    pub fn available_permits(&self) -> usize {
        self.permits.load(Ordering::Relaxed)
    }

    /// Add `n` permits, waking waiters as needed.
    #[inline(always)]
    pub fn add_permits(&self, n: usize) {
        self.permits.fetch_add(n, Ordering::Release);
        self.wait.wake_all();
    }

    /// Close the semaphore, preventing further acquisitions and waking any
    /// tasks waiting in `acquire_many` / `acquire_owned` / `acquire_many_owned`.
    #[inline(always)]
    pub fn close(&self) {
        self.closed.store(true, Ordering::Release);
        self.wait.wake_all();
    }

    /// Returns `true` if [`Self::close`] has been called.
    #[must_use]
    #[inline(always)]
    pub fn is_closed(&self) -> bool {
        self.closed.load(Ordering::Acquire)
    }

    /// Acquire one permit, waiting if none are currently available.
    #[inline(always)]
    pub async fn acquire(&self) -> SemaphorePermit<'_> {
        std::future::poll_fn(|cx| self.poll_acquire(cx, 1)).await
    }

    /// Acquire `n` permits, waiting until enough permits are available or
    /// the semaphore is closed.
    ///
    /// # Errors
    /// Returns [`AcquireError`] if the semaphore is closed.
    #[inline(always)]
    pub async fn acquire_many(&self, n: u32) -> Result<SemaphorePermit<'_>, AcquireError> {
        let count = n as usize;
        std::future::poll_fn(|cx| self.poll_acquire_fallible(cx, count))
            .await
            .map(|()| SemaphorePermit {
                sem: self,
                permits: count,
            })
    }

    /// Acquire one permit in an owned `Arc`.
    ///
    /// # Errors
    /// Returns [`AcquireError`] if the semaphore is closed.
    #[inline(always)]
    pub async fn acquire_owned(self: Arc<Self>) -> Result<OwnedSemaphorePermit, AcquireError> {
        self.acquire_many_owned(1).await
    }

    /// Acquire `n` permits in an owned `Arc`.
    ///
    /// # Errors
    /// Returns [`AcquireError`] if the semaphore is closed.
    #[inline(always)]
    pub async fn acquire_many_owned(
        self: Arc<Self>,
        n: u32,
    ) -> Result<OwnedSemaphorePermit, AcquireError> {
        let count = n as usize;
        std::future::poll_fn(|cx| self.poll_acquire_fallible(cx, count)).await?;
        Ok(OwnedSemaphorePermit {
            sem: self,
            permits: count,
        })
    }

    /// Acquire one permit if immediately available, without waiting.
    ///
    /// # Errors
    /// Returns [`TryAcquireError::NoPermits`] if none are currently free, or
    /// [`TryAcquireError::Closed`] if the semaphore is closed.
    #[inline(always)]
    pub fn try_acquire(&self) -> Result<SemaphorePermit<'_>, TryAcquireError> {
        self.try_acquire_many(1)
    }

    /// Acquire `n` permits if immediately available, without waiting.
    ///
    /// # Errors
    /// Returns [`TryAcquireError::NoPermits`] if fewer than `n` permits are free,
    /// or [`TryAcquireError::Closed`] if the semaphore is closed.
    #[inline(always)]
    pub fn try_acquire_many(&self, n: u32) -> Result<SemaphorePermit<'_>, TryAcquireError> {
        if self.is_closed() {
            return Err(TryAcquireError::Closed);
        }
        let count = n as usize;
        self.try_acquire_n(count)
            .then(|| SemaphorePermit {
                sem: self,
                permits: count,
            })
            .ok_or(TryAcquireError::NoPermits)
    }

    /// Owned counterpart of [`Self::try_acquire`].
    ///
    /// # Errors
    /// Returns [`TryAcquireError::NoPermits`] or [`TryAcquireError::Closed`].
    #[inline(always)]
    pub fn try_acquire_owned(self: Arc<Self>) -> Result<OwnedSemaphorePermit, TryAcquireError> {
        if self.is_closed() {
            return Err(TryAcquireError::Closed);
        }
        self.try_acquire_n(1)
            .then(|| OwnedSemaphorePermit {
                sem: self,
                permits: 1,
            })
            .ok_or(TryAcquireError::NoPermits)
    }

    #[inline]
    fn try_acquire_n(&self, n: usize) -> bool {
        if n == 0 {
            return true;
        }
        let mut current = self.permits.load(Ordering::Relaxed);
        loop {
            if current < n {
                return false;
            }
            match self.permits.compare_exchange_weak(
                current,
                current.wrapping_sub(n),
                Ordering::Acquire,
                Ordering::Relaxed,
            ) {
                Ok(_) => return true,
                Err(observed) => current = observed,
            }
        }
    }

    #[inline]
    fn poll_acquire(&self, cx: &Context<'_>, n: usize) -> Poll<SemaphorePermit<'_>> {
        if !self.wait.has_waiters() && self.try_acquire_n(n) {
            return Poll::Ready(SemaphorePermit {
                sem: self,
                permits: n,
            });
        }
        let token = self.wait.register(cx.waker());
        if self.try_acquire_n(n) {
            self.wait.cancel(token);
            return Poll::Ready(SemaphorePermit {
                sem: self,
                permits: n,
            });
        }
        Poll::Pending
    }

    #[inline]
    fn poll_acquire_fallible(&self, cx: &Context<'_>, n: usize) -> Poll<Result<(), AcquireError>> {
        if self.is_closed() {
            return Poll::Ready(Err(AcquireError));
        }
        if !self.wait.has_waiters() && self.try_acquire_n(n) {
            return Poll::Ready(Ok(()));
        }
        let token = self.wait.register(cx.waker());
        if self.is_closed() {
            self.wait.cancel(token);
            return Poll::Ready(Err(AcquireError));
        }
        if self.try_acquire_n(n) {
            self.wait.cancel(token);
            return Poll::Ready(Ok(()));
        }
        Poll::Pending
    }
}

/// Error returned when acquiring from a closed [`Semaphore`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AcquireError;

impl std::fmt::Display for AcquireError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("semaphore closed")
    }
}

impl std::error::Error for AcquireError {}

/// Error returned by [`Semaphore::try_acquire`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TryAcquireError {
    /// No permits were immediately available.
    NoPermits,
    /// The semaphore has been closed.
    Closed,
}

impl std::fmt::Display for TryAcquireError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::NoPermits => f.write_str("no permits available"),
            Self::Closed => f.write_str("semaphore closed"),
        }
    }
}

impl std::error::Error for TryAcquireError {}

/// RAII permit held on a [`Semaphore`]. Returns the permits (and wakes
/// waiters, if any) on drop.
pub struct SemaphorePermit<'a> {
    sem: &'a Semaphore,
    permits: usize,
}

impl SemaphorePermit<'_> {
    /// Drop this permit without releasing its permits back to the [`Semaphore`].
    #[inline(always)]
    pub fn forget(mut self) {
        self.permits = 0;
    }
}

impl Drop for SemaphorePermit<'_> {
    #[inline(always)]
    fn drop(&mut self) {
        if self.permits > 0 {
            self.sem.permits.fetch_add(self.permits, Ordering::Release);
            if self.permits == 1 {
                self.sem.wait.wake_one();
            } else {
                self.sem.wait.wake_all();
            }
        }
    }
}

/// Owned RAII permit held on an `Arc<Semaphore>`.
pub struct OwnedSemaphorePermit {
    sem: Arc<Semaphore>,
    permits: usize,
}

impl OwnedSemaphorePermit {
    /// Drop this permit without releasing its permits back to the [`Semaphore`].
    #[inline(always)]
    pub fn forget(mut self) {
        self.permits = 0;
    }
}

impl Drop for OwnedSemaphorePermit {
    #[inline(always)]
    fn drop(&mut self) {
        if self.permits > 0 {
            self.sem.permits.fetch_add(self.permits, Ordering::Release);
            if self.permits == 1 {
                self.sem.wait.wake_one();
            } else {
                self.sem.wait.wake_all();
            }
        }
    }
}
