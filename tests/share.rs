//! A piece's share of the pool bounds the sections opened under it: in a
//! task of a scope that another thread runs, and inside `enter`. The pool
//! and the share a piece lends on a helper end with the piece, also when it
//! panics. The share is a bound on the threads: the work of a piece runs
//! on no more threads at once than its share, alone on a larger pool and
//! beside another piece.

use std::cell::RefCell;
use std::collections::HashSet;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::SeqCst};
use std::sync::{Arc, Mutex};
use std::thread::ThreadId;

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
fn serial_scopes_bound_the_body_and_every_task() {
    on_free_workers(|| {
        let check = |sp: &dyn Spawn<'_>| {
            assert_eq!(widest(), 1);
            sp.spawn(Box::new(|_: &dyn Spawn<'_>| {
                assert_eq!(widest(), 1);
                let caller = std::thread::current().id();
                let pool = rspool::current().unwrap().pool;
                pool.run(THREADS, &|_| {
                    assert_eq!(std::thread::current().id(), caller)
                });
                pool.join(&mut || {}, &mut || {
                    assert_eq!(std::thread::current().id(), caller)
                });
            }));
        };
        rspool::scope(Work::ns(0.0), check);
        rspool::current().unwrap().scope(1, check);
        assert_eq!(widest(), THREADS);
    });
}

#[test]
fn the_cost_minimum_is_taken_over_the_available_threads() {
    let dispatch = Dispatch::new(vec![0.0, 0.0, 54.0, 54.0, 54.0]);
    let pool = Arc::new(Workers::new(THREADS).unwrap());
    rspool::install_lent(Lent { pool, dispatch }, || {
        let work = Work::ns(100.0);
        assert_eq!(work.width(4), 4);
        rspool::run_width(2, 2, &|_| {
            assert_eq!(rspool::threads(), 2);
            assert_eq!(work.width(4), 1);
            assert_eq!(Work::ns(f64::INFINITY).width(4), 2);
        });
    });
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

fn on_every_thread(run: impl Fn(&rspool::Piece<'_>), f: impl Fn() + Sync) {
    let arrived = AtomicUsize::new(0);
    run(&|_| {
        arrived.fetch_add(1, SeqCst);
        while arrived.load(SeqCst) < THREADS {
            std::thread::yield_now();
        }
        f();
    });
}

#[test]
fn a_piece_lends_the_pool_on_a_helper_only_while_it_runs() {
    let pool: Arc<dyn Pool> = Arc::new(Workers::new(THREADS).expect("the workers start"));
    let lent = Lent {
        dispatch: Dispatch::free(THREADS),
        pool: pool.clone(),
    };
    rspool::install_lent(lent, || {
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            on_every_thread(
                |f| rspool::run_width(THREADS, THREADS, f),
                || {
                    assert_eq!(rspool::threads(), 1);
                    panic!("piece");
                },
            );
        }));
        assert!(r.is_err());
    });
    let lent_after = AtomicUsize::new(0);
    on_every_thread(
        |f| pool.run_width(THREADS, THREADS, f),
        || {
            if rspool::is_lent() || rspool::threads() != 1 || widest() != 1 {
                lent_after.fetch_add(1, SeqCst);
            }
        },
    );
    assert_eq!(lent_after.into_inner(), 0);
}

#[derive(Default)]
struct ThreadsInside {
    now: AtomicUsize,
    most: AtomicUsize,
    seen: Mutex<HashSet<ThreadId>>,
}

thread_local! {
    static DEPTH: RefCell<Vec<(usize, usize)>> = const { RefCell::new(Vec::new()) };
}

impl ThreadsInside {
    fn inside<R>(&self, f: impl FnOnce() -> R) -> R {
        struct Leave<'a>(&'a ThreadsInside);
        impl Drop for Leave<'_> {
            fn drop(&mut self) {
                let key = self.0 as *const ThreadsInside as usize;
                let last = DEPTH.with(|d| {
                    let mut d = d.borrow_mut();
                    let at = d.iter().position(|e| e.0 == key).expect("entered");
                    d[at].1 -= 1;
                    let last = d[at].1 == 0;
                    if last {
                        d.swap_remove(at);
                    }
                    last
                });
                if last {
                    self.0.now.fetch_sub(1, SeqCst);
                }
            }
        }
        let key = self as *const ThreadsInside as usize;
        let first = DEPTH.with(|d| {
            let mut d = d.borrow_mut();
            match d.iter_mut().find(|e| e.0 == key) {
                Some(e) => {
                    e.1 += 1;
                    false
                }
                None => {
                    d.push((key, 1));
                    true
                }
            }
        });
        if first {
            let now = self.now.fetch_add(1, SeqCst) + 1;
            self.most.fetch_max(now, SeqCst);
            self.seen
                .lock()
                .unwrap()
                .insert(std::thread::current().id());
        }
        let _leave = Leave(self);
        f()
    }

    fn at_once_and_in_total(&self) -> (usize, usize) {
        (self.most.load(SeqCst), self.seen.lock().unwrap().len())
    }
}

const WIDE_POOL: usize = 8;
const CALLER_SHARE: usize = 4;

fn spin(steps: usize) {
    for _ in 0..if cfg!(miri) { steps / 100 } else { steps } {
        std::hint::spin_loop();
    }
}

fn section_install_join_and_task<'s>(t: &'s ThreadsInside, sp: &dyn Spawn<'s>, depth: usize) {
    t.inside(|| {
        spin(2000);
        rspool::run_width(4, 4, &|_| {
            t.inside(|| {
                spin(1000);
                let lent = rspool::current().expect("lent in a task");
                rspool::install_lent(lent, || {
                    rspool::ranges(8, Work::ns(f64::INFINITY), |_| t.inside(|| spin(1000)))
                });
            })
        });
        rspool::join(
            Work::ns(f64::INFINITY),
            || t.inside(|| spin(1000)),
            || t.inside(|| spin(1000)),
        );
        if depth > 0 {
            sp.spawn(Box::new(move |sp: &dyn Spawn<'s>| {
                section_install_join_and_task(t, sp, depth - 1)
            }));
        }
    })
}

fn tasks<'s>(t: &'s ThreadsInside, sp: &dyn Spawn<'s>) {
    for _ in 0..if cfg!(miri) { 2 } else { 48 } {
        sp.spawn(Box::new(move |sp: &dyn Spawn<'s>| {
            section_install_join_and_task(t, sp, 2)
        }));
    }
}

fn caller(t: &ThreadsInside) {
    t.inside(|| rspool::scope(Work::ns(f64::INFINITY), |sp| tasks(t, sp)))
}

fn caller_at_the_pool_width(t: &ThreadsInside) {
    let lent = rspool::current().expect("lent in a piece");
    t.inside(|| lent.scope(WIDE_POOL, |sp| tasks(t, sp)))
}

fn caller_through_another_pool(t: &ThreadsInside) {
    let tasks = if cfg!(miri) { 2 } else { 16 };
    let here = &rspool::current().expect("lent in a piece");
    let other: Arc<dyn Pool> = Arc::new(Workers::new(2).expect("the other pool"));
    let other = &other;
    t.inside(|| {
        rspool::scope(Work::ns(f64::INFINITY), |sp| {
            for _ in 0..tasks {
                sp.spawn(Box::new(move |_: &dyn Spawn<'_>| {
                    t.inside(|| {
                        rspool::install(other.clone(), || {
                            rspool::scope(Work::ns(f64::INFINITY), |_| {
                                rspool::install_lent(here.clone(), || {
                                    rspool::run_width(4, 4, &|_| t.inside(|| spin(1000)))
                                })
                            })
                        })
                    })
                }));
            }
        })
    })
}

fn opened_in_another_pool(t: &ThreadsInside, open: fn(&(dyn Fn() + Sync))) {
    let tasks = if cfg!(miri) { 2 } else { 16 };
    let here = &rspool::current().expect("lent in a piece");
    let other: Arc<dyn Pool> = Arc::new(Workers::new(CALLER_SHARE).expect("the other pool"));
    let other = &other;
    let theirs = &Mutex::new(HashSet::new());
    let inside_if_mine = move |f: &dyn Fn()| {
        let mine = !theirs
            .lock()
            .unwrap()
            .contains(&std::thread::current().id());
        match mine {
            true => t.inside(f),
            false => f(),
        }
    };
    t.inside(|| {
        rspool::scope(Work::ns(f64::INFINITY), |sp| {
            for _ in 0..tasks {
                sp.spawn(Box::new(move |_: &dyn Spawn<'_>| {
                    inside_if_mine(&|| {
                        let issuer = std::thread::current().id();
                        rspool::install(other.clone(), || {
                            open(&|| {
                                if std::thread::current().id() != issuer {
                                    theirs.lock().unwrap().insert(std::thread::current().id());
                                }
                                rspool::install_lent(here.clone(), || {
                                    rspool::run_width(4, 4, &|_| inside_if_mine(&|| spin(1000)))
                                })
                            })
                        })
                    })
                }));
            }
        })
    })
}

fn tasks_of_another_pool(work: &(dyn Fn() + Sync)) {
    rspool::scope(Work::ns(f64::INFINITY), |sp| {
        for _ in 0..CALLER_SHARE {
            sp.spawn(Box::new(move |_: &dyn Spawn<'_>| work()));
        }
    })
}

fn pieces_of_another_pool(work: &(dyn Fn() + Sync)) {
    let arrived = &AtomicUsize::new(0);
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(2);
    rspool::run_width(2, 2, &|_| {
        arrived.fetch_add(1, SeqCst);
        while !cfg!(miri) && arrived.load(SeqCst) < 2 && std::time::Instant::now() < deadline {
            std::thread::yield_now();
        }
        work()
    })
}

fn caller_via_other_tasks(t: &ThreadsInside) {
    opened_in_another_pool(t, tasks_of_another_pool)
}

fn caller_via_other_pieces(t: &ThreadsInside) {
    opened_in_another_pool(t, pieces_of_another_pool)
}

fn callers(active: usize) -> Vec<ThreadsInside> {
    callers_opening(active, caller)
}

fn callers_opening(active: usize, open: fn(&ThreadsInside)) -> Vec<ThreadsInside> {
    let seats_kept_longer_than_the_test = match cfg!(miri) {
        true => rspool::constants::SPIN,
        false => std::time::Duration::from_secs(10),
    };
    let pool: Arc<dyn Pool> = Arc::new(
        Workers::with_spin(WIDE_POOL, seats_kept_longer_than_the_test).expect("the workers"),
    );
    let tallies: Vec<ThreadsInside> = (0..active).map(|_| ThreadsInside::default()).collect();
    let lent = Lent {
        dispatch: Dispatch::free(WIDE_POOL),
        pool,
    };
    let pieces = WIDE_POOL / CALLER_SHARE;
    rspool::install_lent(lent, || {
        rspool::run_width(pieces, pieces, &|i| {
            assert_eq!(rspool::threads(), CALLER_SHARE);
            if let Some(t) = tallies.get(i) {
                open(t);
            }
        })
    });
    tallies
}

fn bounded(t: &ThreadsInside) {
    let (at_once, in_total) = t.at_once_and_in_total();
    assert!(at_once >= 1);
    assert!(
        at_once <= CALLER_SHARE,
        "{at_once} threads at once in a share of {CALLER_SHARE}"
    );
    if !cfg!(miri) {
        assert!(
            in_total <= CALLER_SHARE,
            "{in_total} threads in total in a share of {CALLER_SHARE}"
        );
    }
}

#[test]
fn a_scope_runs_on_its_share_alone_on_a_larger_pool() {
    let rounds = if cfg!(miri) { 1 } else { 10 };
    for _ in 0..rounds {
        callers(1).iter().for_each(bounded);
    }
}

#[test]
fn callers_side_by_side_run_on_their_shares() {
    let rounds = if cfg!(miri) { 1 } else { 10 };
    for _ in 0..rounds {
        callers(WIDE_POOL / CALLER_SHARE).iter().for_each(bounded);
    }
}

fn bounded_alone(open: fn(&ThreadsInside)) {
    let rounds = if cfg!(miri) { 1 } else { 10 };
    for _ in 0..rounds {
        callers_opening(1, open).iter().for_each(bounded);
    }
}

#[test]
fn a_scope_of_the_pool_width_runs_on_the_share() {
    bounded_alone(caller_at_the_pool_width);
}

#[test]
fn work_opened_through_another_pool_stays_in_the_scope() {
    bounded_alone(caller_through_another_pool);
}

#[test]
fn work_opened_in_a_task_on_a_thread_of_another_pool_stays_in_the_scope() {
    bounded_alone(caller_via_other_tasks);
}

#[test]
fn work_opened_in_a_piece_on_a_thread_of_another_pool_stays_in_the_scope() {
    bounded_alone(caller_via_other_pieces);
}

fn at_once_with_owner_waiting(open: fn(&ThreadsInside)) -> usize {
    let t = ThreadsInside::default();
    let started = AtomicBool::new(false);
    let pool: Arc<dyn Pool> = Arc::new(Workers::new(WIDE_POOL).expect("the workers"));
    let lent = Lent {
        dispatch: Dispatch::free(WIDE_POOL),
        pool,
    };
    rspool::install_lent(lent, || {
        rspool::scope(Work::ns(f64::INFINITY), |sp| {
            let (t, started) = (&t, &started);
            sp.spawn(Box::new(move |_: &dyn Spawn<'_>| {
                started.store(true, SeqCst);
                std::thread::sleep(std::time::Duration::from_millis(30));
                open(t);
            }));
            while !started.load(SeqCst) {
                std::thread::yield_now();
            }
        })
    });
    t.at_once_and_in_total().0
}

fn until_a_second_thread_is_inside(t: &ThreadsInside) {
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(2);
    t.inside(|| {
        while !cfg!(miri) && t.most.load(SeqCst) < 2 && std::time::Instant::now() < deadline {
            std::thread::yield_now();
        }
    })
}

#[test]
fn work_inside_a_task_takes_a_free_seat_while_the_owner_waits() {
    let rounds = if cfg!(miri) { 1 } else { 10 };
    for _ in 0..rounds {
        let section = at_once_with_owner_waiting(|t| {
            rspool::run_width(2, 2, &|_| until_a_second_thread_is_inside(t))
        });
        let scope = at_once_with_owner_waiting(|t| {
            rspool::scope(Work::ns(f64::INFINITY), |sp| {
                for _ in 0..2 {
                    sp.spawn(Box::new(move |_: &dyn Spawn<'_>| {
                        until_a_second_thread_is_inside(t)
                    }));
                }
            })
        });
        if !cfg!(miri) {
            assert_eq!(section, 2, "threads at once in a section of 2 pieces");
            assert_eq!(scope, 2, "threads at once in a scope of 2 tasks");
        }
    }
}
