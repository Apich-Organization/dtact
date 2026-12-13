//! Exercises `dtact_util::task::{yield_now, TaskTracker}`.

use dtact_util::task::{TaskTracker, yield_now};
use std::future::Future;
use std::pin::pin;
use std::task::{Context, Poll, Waker};

fn block_on<F: Future>(fut: F) -> F::Output {
    let mut cx = Context::from_waker(Waker::noop());
    let mut fut = pin!(fut);
    loop {
        match fut.as_mut().poll(&mut cx) {
            Poll::Ready(v) => return v,
            Poll::Pending => std::thread::yield_now(),
        }
    }
}

#[test]
fn yield_now_yields_once_then_completes() {
    let mut cx = Context::from_waker(Waker::noop());
    let mut fut = pin!(yield_now());
    assert!(matches!(fut.as_mut().poll(&mut cx), Poll::Pending));
    assert!(matches!(fut.as_mut().poll(&mut cx), Poll::Ready(())));
}

#[test]
fn task_tracker_lifecycle_and_concurrent_tokens() {
    let tracker = TaskTracker::new();
    assert!(!tracker.is_closed());
    assert!(tracker.is_empty());

    let tok1 = tracker.token();
    let tok2 = tok1.clone();
    assert_eq!(tracker.len(), 2);

    assert!(tracker.close());
    assert!(!tracker.close());
    assert!(tracker.is_closed());

    let mut cx = Context::from_waker(Waker::noop());
    let mut wait_fut = pin!(tracker.wait());
    assert!(matches!(wait_fut.as_mut().poll(&mut cx), Poll::Pending));

    drop(tok1);
    assert_eq!(tracker.len(), 1);
    assert!(matches!(wait_fut.as_mut().poll(&mut cx), Poll::Pending));

    drop(tok2);
    assert!(tracker.is_empty());
    assert!(matches!(wait_fut.as_mut().poll(&mut cx), Poll::Ready(())));

    assert!(tracker.reopen());
    assert!(!tracker.is_closed());

    let out = block_on(tracker.track_future(async { 99 }));
    assert_eq!(out, 99);
    assert!(tracker.is_empty());
    tracker.close();
    block_on(tracker.wait());
}
