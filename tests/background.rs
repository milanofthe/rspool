//! Background jobs run one after the other on the threads of the lent pool,
//! never one inside another: a job that waits for the pieces of its `map`
//! does not start the next queued job on its own stack, so the depth of a
//! thread's stack does not grow with the number of queued jobs.

use std::cell::Cell;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use rspool::background::{drain, map, submit};
use rspool::{install, Pool, Workers};

const QUEUED_JOBS: usize = 8000;
const PIECES: usize = 64;
const THREADS: usize = 4;

thread_local! {
    static JOBS_ON_THIS_STACK: Cell<usize> = const { Cell::new(0) };
}

#[test]
fn queued_jobs_do_not_nest() {
    let deepest = Arc::new(AtomicUsize::new(0));
    let done = Arc::new(AtomicUsize::new(0));
    let pool: Arc<dyn Pool> = Arc::new(Workers::new(THREADS).expect("the workers start"));
    install(pool.clone(), || submit_all(&deepest, &done));
    drain();
    assert_eq!(done.load(Ordering::Relaxed), QUEUED_JOBS);
    assert_eq!(
        deepest.load(Ordering::Relaxed),
        1,
        "jobs nested on one thread's stack"
    );
}

fn submit_all(deepest: &Arc<AtomicUsize>, done: &Arc<AtomicUsize>) {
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
        });
    }
}
