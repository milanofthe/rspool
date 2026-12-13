//! A piece's share of the pool bounds the sections opened under it: in a
//! task of a scope that another thread runs, and inside `enter`.

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::SeqCst};
use std::sync::Arc;

use rspool::{Dispatch, Lent, Pool, Spawn, Work, Workers};

const THREADS: usize = 4;
const PIECES: usize = 2;
const SHARE: usize = THREADS / PIECES;

fn widest() -> usize {
    Work::ns(f64::INFINITY).width(usize::MAX)
}

fn on_free_workers(f: impl FnOnce()) {
    let pool: Arc<dyn Pool> = Arc::new(Workers::new(THREADS).expect("the workers start"));
    let lent = Lent {
        dispatch: Dispatch::free(THREADS),
        pool,
    };
    rspool::install_lent(lent, f);
}

#[test]
fn a_task_run_by_another_thread_keeps_the_share_of_its_issuer() {
    on_free_workers(|| {
        let (ran, off_share) = (&AtomicUsize::new(0), &AtomicUsize::new(0));
        let record = move || {
            ran.fetch_add(1, SeqCst);
            if widest() != SHARE {
                off_share.fetch_add(1, SeqCst);
            }
        };
        rspool::run_width(PIECES, PIECES, &|_| {
            assert_eq!(widest(), SHARE);
            let issuer = std::thread::current().id();
            let taken = &AtomicBool::new(false);
            rspool::scope(Work::ns(f64::INFINITY), |sp| {
                sp.spawn(Box::new(move |sp: &dyn Spawn<'_>| {
                    assert_ne!(std::thread::current().id(), issuer);
                    record();
                    sp.spawn(Box::new(move |_: &dyn Spawn<'_>| record()));
                    taken.store(true, SeqCst);
                }));
                while !taken.load(SeqCst) {
                    std::thread::yield_now();
                }
            });
        });
        assert_eq!(ran.load(SeqCst), 2 * PIECES);
        assert_eq!(off_share.load(SeqCst), 0);
    });
}

#[test]
fn enter_keeps_the_share_of_its_caller() {
    on_free_workers(|| {
        assert_eq!(rspool::enter(Work::ns(f64::INFINITY), widest), THREADS);
        let inside = AtomicUsize::new(0);
        rspool::run_width(PIECES, PIECES, &|_| {
            let w = rspool::enter(Work::ns(f64::INFINITY), widest);
            inside.fetch_max(w, SeqCst);
        });
        assert_eq!(inside.into_inner(), SHARE);
        assert_eq!(widest(), THREADS, "the share comes back after enter");
    });
}
