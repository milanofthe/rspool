//! Background jobs run one after the other on their threads, never one inside
//! another: a job that waits for the pieces of its `map` does not start the
//! next queued job on its own stack, so the depth of a thread's stack does
//! not grow with the number of queued jobs.
#![cfg(feature = "rayon")]

use std::cell::Cell;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use rspool::background::{drain, map, submit};

const QUEUED_JOBS: usize = 8000;
const PIECES: usize = 64;

thread_local! {
    static JOBS_ON_THIS_STACK: Cell<usize> = const { Cell::new(0) };
}

#[test]
fn queued_jobs_do_not_nest() {
    let deepest = Arc::new(AtomicUsize::new(0));
    let done = Arc::new(AtomicUsize::new(0));
    for _ in 0..QUEUED_JOBS {
        let (deepest, done) = (deepest.clone(), done.clone());
        submit(move || {
            let depth = JOBS_ON_THIS_STACK.with(|d| {
                d.set(d.get() + 1);
                d.get()
            });
            deepest.fetch_max(depth, Ordering::Relaxed);
            if map(PIECES, |i| i) == (0..PIECES).collect::<Vec<_>>() {
                done.fetch_add(1, Ordering::Relaxed);
            }
            JOBS_ON_THIS_STACK.with(|d| d.set(d.get() - 1));
        })
        .expect("the background threads start");
    }
    drain();
    assert_eq!(done.load(Ordering::Relaxed), QUEUED_JOBS);
    assert_eq!(
        deepest.load(Ordering::Relaxed),
        1,
        "jobs nested on one thread's stack"
    );
}
