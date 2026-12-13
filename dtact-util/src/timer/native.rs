//! Native timer backend: a hashed timing wheel (Varghese & Lauck), the
//! standard O(1)-amortized-insert/fire structure for high-churn timer
//! workloads — single global heap-based timers do not belong in this
//! codebase.
//!
//! Layout: `WHEEL_SIZE` (256) buckets, each covering one `TICK` (1ms) of
//! wall-clock time, so one full rotation spans `WHEEL_SIZE * TICK` = 256ms.
//! A timer whose deadline falls further out than one rotation is placed in
//! its target slot immediately with a `rounds` counter set to how many full
//! rotations must elapse before it's live; each time the wheel revisits that
//! slot it decrements `rounds` until it reaches zero, at which point the
//! timer actually fires. This is the classic single-level hashed wheel with
//! implicit "cascading via rounds" instead of a multi-tier hierarchy —
//! O(1) insert, O(1) amortized fire, bounded per-tick work.
//!
//! **Zero-lock hot path.** Each bucket is a [`crate::lockfree::MpmcStack`]
//! (lock-free Treiber stack) instead of a `Mutex<Vec<_>>` — 256-way
//! sharding *and* no OS mutex/futex on either the insert or the per-tick
//! drain. Per-timer completion state is plain atomics
//! (`AtomicBool`/`AtomicI8` for the rounds counter) plus an
//! [`crate::lockfree::AtomicWakerSlot`] instead of `Mutex<Option<Waker>>`.
//! The worker thread idles via `thread::park()`/`Thread::unpark()`
//! (a futex under the hood, not a `Condvar`) rather than blocking on a
//! `Mutex`-guarded `Condvar::wait`.
//!
//! Cancellation is lazy: a dropped [`DtactSleep`] simply lets its
//! `Arc<Node>` refcount hit zero without being scrubbed out of its bucket;
//! the wheel drops the last reference silently when its round comes up
//! (waking nobody, since nothing is listening), so no O(n) linear removal
//! is ever needed on the hot cancel path.

use crate::lockfree::{AtomicWakerSlot, MpmcStack};
use std::future::Future;
use std::pin::Pin;
use std::sync::atomic::{AtomicI32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock};
use std::task::{Context, Poll};
use std::thread::Thread;
use std::time::{Duration, Instant};

const WHEEL_BITS: u32 = 8;
const WHEEL_SIZE: usize = 1 << WHEEL_BITS; // 256 slots
const WHEEL_MASK: u64 = (WHEEL_SIZE as u64) - 1;
const TICK: Duration = Duration::from_millis(1);
/// Sentinel meaning "not yet fired" for `SleepState::done`, stored as a
/// plain atomic rather than a bool so the fire path is a single
/// store+wake with no separate flag/result pair to keep in sync.
const PENDING: i32 = 0;
const DONE: i32 = 1;

#[repr(align(64))]
struct SleepState {
    /// PENDING (0) or DONE (1) — see constants above.
    status: AtomicI32,
    waker: AtomicWakerSlot,
}

#[repr(align(64))]
struct Node {
    state: Arc<SleepState>,
    /// Remaining full rotations before this node is eligible to fire.
    /// Decremented with `Relaxed` `fetch_sub` — only ever touched by the
    /// single wheel worker thread, so no synchronization is needed beyond
    /// what already orders bucket drains (each tick fully drains and
    /// rebuilds its bucket via `MpmcStack::drain_all`/`push`).
    rounds: AtomicUsize,
}

#[repr(align(64))]
struct Wheel {
    buckets: Box<[MpmcStack<Arc<Node>>]>,
    /// Absolute tick counter, advanced only by the single worker thread.
    current_tick: AtomicU64,
    pending: AtomicUsize,
    start: Instant,
    worker: OnceLock<Thread>,
}

static WHEEL: OnceLock<Arc<Wheel>> = OnceLock::new();

fn wheel() -> &'static Arc<Wheel> {
    WHEEL.get_or_init(|| {
        let mut buckets = Vec::with_capacity(WHEEL_SIZE);
        for _ in 0..WHEEL_SIZE {
            buckets.push(MpmcStack::new());
        }
        let w = Arc::new(Wheel {
            buckets: buckets.into_boxed_slice(),
            current_tick: AtomicU64::new(0),
            pending: AtomicUsize::new(0),
            start: Instant::now(),
            worker: OnceLock::new(),
        });
        let worker_wheel = Arc::clone(&w);
        let handle = std::thread::Builder::new()
            .name("dtact-timer-wheel".into())
            .spawn(move || worker_loop(&worker_wheel))
            .expect("failed to spawn dtact-timer-wheel worker thread");
        let _ = w.worker.set(handle.thread().clone());
        w
    })
}

fn worker_loop(w: &Arc<Wheel>) {
    loop {
        // Idle-park: no pending timers anywhere, avoid ticking for nothing.
        // `park_timeout` also guards against a lost wakeup race between
        // the emptiness check and the park call — worst case we wake up
        // to nothing pending and loop back around within 50ms.
        if w.pending.load(Ordering::Acquire) == 0 {
            std::thread::park_timeout(Duration::from_millis(50));
            continue;
        }

        let tick = w.current_tick.load(Ordering::Relaxed);
        let tick_deadline = w.start + TICK * (tick as u32 + 1);
        let now = Instant::now();
        if tick_deadline > now {
            std::thread::park_timeout(tick_deadline - now);
            // Re-loop regardless of whether we were woken early by a new
            // registration or by the timeout — the top-of-loop deadline
            // check below re-derives whether it's actually time to tick.
            if Instant::now() < tick_deadline {
                continue;
            }
        }

        let tick = w.current_tick.fetch_add(1, Ordering::Relaxed) + 1;
        let slot = (tick & WHEEL_MASK) as usize;

        let bucket = &w.buckets[slot];
        if bucket.is_empty() {
            continue;
        }
        let batch = bucket.drain_all();
        let mut fired = 0usize;
        for node in batch {
            let rounds = node.rounds.load(Ordering::Relaxed);
            if rounds == 0 {
                node.state.status.store(DONE, Ordering::Release);
                node.state.waker.take_and_wake();
                fired += 1;
            } else {
                node.rounds.fetch_sub(1, Ordering::Relaxed);
                bucket.push(node);
            }
        }
        if fired > 0 {
            w.pending.fetch_sub(fired, Ordering::AcqRel);
        }
    }
}

fn register(deadline: Instant) -> Arc<SleepState> {
    let now = Instant::now();

    // A deadline that's already passed (including `Duration::ZERO`
    // sleeps) must fire immediately rather than going through the wheel:
    // inserting into the *current* tick's bucket would place it in a slot
    // the worker just finished draining, which then wouldn't be revisited
    // for a full rotation (`WHEEL_SIZE` ticks, ~256ms) — a "zero-duration"
    // sleep would then take up to a quarter-second instead of resolving
    // on the very next poll. Short-circuiting here also avoids waking the
    // wheel worker thread at all for a no-op sleep.
    if deadline <= now {
        return Arc::new(SleepState {
            status: AtomicI32::new(DONE),
            waker: AtomicWakerSlot::new(),
        });
    }

    let w = wheel();
    let state = Arc::new(SleepState {
        status: AtomicI32::new(PENDING),
        waker: AtomicWakerSlot::new(),
    });

    let remaining = deadline - now;
    let ticks_from_now = remaining.as_nanos().div_ceil(TICK.as_nanos()) as u64;

    let current_tick = w.current_tick.load(Ordering::Relaxed);
    let target_tick = current_tick + ticks_from_now;
    let slot = (target_tick & WHEEL_MASK) as usize;
    let rounds = (ticks_from_now >> WHEEL_BITS) as usize;

    let node = Arc::new(Node {
        state: Arc::clone(&state),
        rounds: AtomicUsize::new(rounds),
    });

    w.buckets[slot].push(node);
    w.pending.fetch_add(1, Ordering::AcqRel);
    if let Some(t) = w.worker.get() {
        t.unpark();
    }

    state
}

/// A future that completes once, after the given [`Duration`] has elapsed.
pub struct DtactSleep {
    deadline: Instant,
    state: Arc<SleepState>,
}

impl DtactSleep {
    /// Sleep for `duration` from now.
    #[must_use]
    pub fn new(duration: Duration) -> Self {
        Self::until(Instant::now() + duration)
    }

    /// Sleep until the given `deadline` (already-elapsed deadlines
    /// resolve on the very next wheel tick).
    #[must_use]
    pub fn until(deadline: Instant) -> Self {
        Self {
            deadline,
            state: register(deadline),
        }
    }

    /// Returns the instant at which this sleep future is scheduled to complete.
    #[must_use]
    pub const fn deadline(&self) -> Instant {
        self.deadline
    }

    /// Returns `true` if this sleep's deadline has already elapsed.
    #[must_use]
    pub fn is_elapsed(&self) -> bool {
        self.state.status.load(Ordering::Acquire) == DONE || Instant::now() >= self.deadline
    }

    /// Reset this sleep future to a new `deadline`.
    pub fn reset(mut self: Pin<&mut Self>, deadline: Instant) {
        self.deadline = deadline;
        self.state = register(deadline);
    }
}

impl Future for DtactSleep {
    type Output = ();

    fn poll(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<()> {
        if self.state.status.load(Ordering::Acquire) == DONE {
            return Poll::Ready(());
        }
        self.state.waker.register(cx.waker());
        // Re-check after installing the waker to close the race where the
        // wheel fired between the initial load and the waker install.
        if self.state.status.load(Ordering::Acquire) == DONE {
            return Poll::Ready(());
        }
        Poll::Pending
    }
}

/// Convenience free function mirroring `tokio::time::sleep`.
#[must_use]
pub fn sleep(duration: Duration) -> DtactSleep {
    DtactSleep::new(duration)
}

/// Convenience free function mirroring `tokio::time::sleep_until`.
#[must_use]
pub fn sleep_until(deadline: Instant) -> DtactSleep {
    DtactSleep::until(deadline)
}

/// Configures how [`DtactInterval::tick`] catches up after missing one
/// or more ticks.
///
/// A tick is "missed" when the interval isn't polled promptly enough —
/// e.g. the caller was busy doing other work. Mirrors
/// `tokio::time::MissedTickBehavior`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum MissedTickBehavior {
    /// Fire every missed tick back-to-back with no delay between them
    /// until caught up, then resume the original cadence. `next` always
    /// advances by exactly one `period` per `tick()` call, so a caller
    /// that fell behind sees a burst of immediately-ready `tick()`
    /// calls rather than any ticks being silently dropped. The default,
    /// matching `tokio::time::MissedTickBehavior`'s own default.
    #[default]
    Burst,
    /// Skip every missed tick: the next scheduled time jumps straight to
    /// the next period boundary that's still in the future, rather than
    /// firing once for each one that was missed.
    Skip,
    /// Reset the schedule relative to when the late tick actually fired,
    /// not the original cadence — the next tick is `period` after *now*,
    /// not after the missed tick's originally-scheduled time.
    Delay,
}

/// A repeating timer. `tick()` is a plain async method mirroring
/// `tokio::time::Interval::tick`.
pub struct DtactInterval {
    period: Duration,
    next: Instant,
    missed_tick_behavior: MissedTickBehavior,
}

impl DtactInterval {
    /// Build an interval firing every `period`, starting one `period`
    /// from now, with the default [`MissedTickBehavior::Burst`] catch-up
    /// policy (change it via [`Self::set_missed_tick_behavior`]).
    ///
    /// # Panics
    ///
    /// Panics if `period` is zero — a zero-length period has no sensible
    /// tick rate and almost always indicates a caller bug (e.g. an
    /// unintended default `Duration::ZERO`).
    #[must_use]
    pub fn new(period: Duration) -> Self {
        assert!(
            period > Duration::ZERO,
            "dtact-timer: interval period must be > 0"
        );
        Self {
            period,
            next: Instant::now() + period,
            missed_tick_behavior: MissedTickBehavior::default(),
        }
    }

    /// Build an interval firing every `period`, starting at `start`.
    ///
    /// # Panics
    /// Panics if `period` is zero.
    #[must_use]
    pub fn at(start: Instant, period: Duration) -> Self {
        assert!(
            period > Duration::ZERO,
            "dtact-timer: interval period must be > 0"
        );
        Self {
            period,
            next: start,
            missed_tick_behavior: MissedTickBehavior::default(),
        }
    }

    /// Returns the period of this interval.
    #[must_use]
    pub const fn period(&self) -> Duration {
        self.period
    }

    /// Reset the interval to fire one `period` from now.
    pub fn reset(&mut self) {
        self.next = Instant::now() + self.period;
    }

    /// Reset the interval to fire immediately on the next [`Self::tick`].
    pub fn reset_immediately(&mut self) {
        self.next = Instant::now();
    }

    /// Reset the interval to fire after `after` has elapsed.
    pub fn reset_after(&mut self, after: Duration) {
        self.next = Instant::now() + after;
    }

    /// The current missed-tick catch-up policy.
    #[must_use]
    pub const fn missed_tick_behavior(&self) -> MissedTickBehavior {
        self.missed_tick_behavior
    }

    /// Change the missed-tick catch-up policy. Takes effect starting
    /// from the next [`Self::tick`] call — doesn't retroactively change
    /// how the interval caught up (or didn't) from any prior lateness.
    pub const fn set_missed_tick_behavior(&mut self, behavior: MissedTickBehavior) {
        self.missed_tick_behavior = behavior;
    }

    /// Wait for the next tick, returning the `Instant` it fired at.
    pub async fn tick(&mut self) -> Instant {
        DtactSleep::until(self.next).await;
        let fired_at = self.next;
        match self.missed_tick_behavior {
            MissedTickBehavior::Burst => {
                self.next += self.period;
            }
            MissedTickBehavior::Skip => {
                // Advance by whole periods to the next boundary still in
                // the future, rather than firing once per missed tick.
                let now = Instant::now();
                let mut next = self.next + self.period;
                while next <= now {
                    next += self.period;
                }
                self.next = next;
            }
            MissedTickBehavior::Delay => {
                self.next = Instant::now() + self.period;
            }
        }
        fired_at
    }
}

/// Convenience free function mirroring `tokio::time::interval`.
#[must_use]
pub fn interval(period: Duration) -> DtactInterval {
    DtactInterval::new(period)
}

/// Convenience free function mirroring `tokio::time::interval_at`.
#[must_use]
pub fn interval_at(start: Instant, period: Duration) -> DtactInterval {
    DtactInterval::at(start, period)
}

/// Error returned by [`DtactTimeout`] when the wrapped future does not
/// complete before the deadline.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TimeoutError;

impl std::fmt::Display for TimeoutError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "dtact-timer: deadline elapsed before the future completed"
        )
    }
}

impl std::error::Error for TimeoutError {}

/// Wraps a future with a deadline: resolves to `Ok(F::Output)` if the inner
/// future completes first, or `Err(TimeoutError)` if the deadline elapses
/// first.
pub struct DtactTimeout<F> {
    inner: Pin<Box<F>>,
    sleep: DtactSleep,
}

impl<F> DtactTimeout<F> {
    /// Wrap `inner`, racing it against a `duration`-long deadline.
    pub fn new(duration: Duration, inner: F) -> Self {
        Self {
            inner: Box::pin(inner),
            sleep: DtactSleep::new(duration),
        }
    }

    /// Wrap `inner`, racing it against `deadline`.
    pub fn until(deadline: Instant, inner: F) -> Self {
        Self {
            inner: Box::pin(inner),
            sleep: DtactSleep::until(deadline),
        }
    }
}

impl<F: Future> Future for DtactTimeout<F> {
    type Output = Result<F::Output, TimeoutError>;

    fn poll(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
        let this = self.get_mut();
        if let Poll::Ready(v) = this.inner.as_mut().poll(cx) {
            return Poll::Ready(Ok(v));
        }
        match Pin::new(&mut this.sleep).poll(cx) {
            Poll::Ready(()) => Poll::Ready(Err(TimeoutError)),
            Poll::Pending => Poll::Pending,
        }
    }
}

/// Convenience free function mirroring `tokio::time::timeout`.
pub fn timeout<F: Future>(duration: Duration, fut: F) -> DtactTimeout<F> {
    DtactTimeout::new(duration, fut)
}

/// Convenience free function mirroring `tokio::time::timeout_at`.
pub fn timeout_at<F: Future>(deadline: Instant, fut: F) -> DtactTimeout<F> {
    DtactTimeout::until(deadline, fut)
}
