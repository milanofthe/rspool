//! `join`, `scope` and `enter` run every piece once and give the caller its
//! results, on a lent pool and where nothing is lent.

use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
use std::sync::Arc;

use rspool::{enter, install, join, scope, Spawn, Work, Workers};

const TASKS: usize = 1000;

fn tree(sp: &dyn Spawn<'_>, depth: usize, ran: &'static AtomicUsize) {
    ran.fetch_add(1, Relaxed);
    if depth > 0 {
        for _ in 0..2 {
            sp.spawn(Box::new(move |sp| tree(sp, depth - 1, ran)));
        }
    }
}

fn check(ran: &'static AtomicUsize) {
    let wide = Work::ns(f64::INFINITY);
    assert_eq!(join(wide, || 1, || 2), (1, 2));
    ran.store(0, Relaxed);
    let r = scope(wide, |sp| {
        for _ in 0..TASKS {
            sp.spawn(Box::new(move |sp| tree(sp, 3, ran)));
        }
        7
    });
    assert_eq!((r, ran.load(Relaxed)), (7, TASKS * 15));
    assert_eq!(enter(Work::ns(f64::INFINITY), || 3), 3);
}

#[test]
fn here_and_on_a_lent_pool() {
    static RAN: AtomicUsize = AtomicUsize::new(0);
    check(&RAN);
    let pool = Arc::new(Workers::new(4).expect("the workers start"));
    install(pool, || check(&RAN));
}
