//! The workers: every piece once, awake or woken; a section gets its width
//! and no more; sections nest, and a thread waiting for its section runs
//! the pieces of another; threads outside the pool share it; a section
//! returns only after its helpers left it; panics reach the section that
//! waits.

#[test]
fn workers_run_every_piece_once_awake_or_woken() {
    use rspool::{Pool, Workers};
    use std::sync::atomic::{AtomicUsize, Ordering};
    let spin = std::time::Duration::from_micros(50);
    let longer_than_spin = std::time::Duration::from_millis(2);
    let w = Workers::with_spin(4, spin).unwrap();
    let hits: Vec<AtomicUsize> = (0..500).map(|_| AtomicUsize::new(0)).collect();
    let rounds = if cfg!(miri) { 20 } else { 200 };
    for round in 0..rounds {
        w.run(500, &|i| {
            hits[i].fetch_add(1, Ordering::Relaxed);
        });
        if round % (rounds / 4) == 0 {
            std::thread::sleep(longer_than_spin);
        }
    }
    assert!(hits.iter().all(|h| h.load(Ordering::Relaxed) == rounds));
}

#[test]
fn a_panic_in_a_piece_reaches_the_caller() {
    use rspool::{Pool, Workers};
    let w = Workers::new(3).unwrap();
    let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        w.run(64, &|i| assert!(i != 37, "piece 37"));
    }));
    assert!(r.is_err());
    let n = std::sync::atomic::AtomicUsize::new(0);
    w.run(64, &|_| {
        n.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    });
    assert_eq!(n.into_inner(), 64, "the pool runs after a panic");
}

#[test]
fn sections_nest_on_the_workers() {
    use rspool::{Pool, Spawn, Workers};
    use std::sync::atomic::{AtomicUsize, Ordering};
    let w = Workers::new(4).unwrap();
    let hits: Vec<AtomicUsize> = (0..16 * 32 * 2).map(|_| AtomicUsize::new(0)).collect();
    let tasks = AtomicUsize::new(0);
    let rounds = if cfg!(miri) { 2 } else { 20 };
    for _ in 0..rounds {
        w.run(16, &|i| {
            w.run(32, &|j| {
                let k = (i * 32 + j) * 2;
                let (h0, h1) = (&hits[k], &hits[k + 1]);
                w.join(
                    &mut || {
                        h0.fetch_add(1, Ordering::Relaxed);
                    },
                    &mut || {
                        h1.fetch_add(1, Ordering::Relaxed);
                    },
                );
            });
            w.scope(&mut |s: &dyn Spawn<'_>| {
                for _ in 0..3 {
                    let tasks = &tasks;
                    s.spawn(Box::new(move |s: &dyn Spawn<'_>| {
                        tasks.fetch_add(1, Ordering::Relaxed);
                        s.spawn(Box::new(move |_: &dyn Spawn<'_>| {
                            tasks.fetch_add(1, Ordering::Relaxed);
                        }));
                    }));
                }
            });
        });
    }
    assert!(hits.iter().all(|h| h.load(Ordering::Relaxed) == rounds));
    assert_eq!(tasks.into_inner(), rounds * 16 * 6);
}

#[test]
fn threads_outside_the_pool_share_it() {
    use rspool::{Pool, Workers};
    use std::sync::atomic::{AtomicUsize, Ordering};
    let w = Workers::new(3).unwrap();
    let n = AtomicUsize::new(0);
    let rounds = if cfg!(miri) { 20 } else { 200 };
    std::thread::scope(|s| {
        for _ in 0..4 {
            s.spawn(|| {
                for _ in 0..rounds {
                    w.run(17, &|_| {
                        w.run(5, &|_| {
                            n.fetch_add(1, Ordering::Relaxed);
                        });
                    });
                }
            });
        }
    });
    assert_eq!(n.into_inner(), 4 * rounds * 17 * 5);
}

#[test]
fn a_panic_in_a_task_or_a_side_reaches_its_section() {
    use rspool::{Pool, Spawn, Workers};
    let w = Workers::new(3).unwrap();
    let side = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        w.join(&mut || {}, &mut || panic!("side"));
    }));
    assert!(side.is_err());
    let task = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        w.scope(&mut |s: &dyn Spawn<'_>| {
            s.spawn(Box::new(|_: &dyn Spawn<'_>| panic!("task")));
        });
    }));
    assert!(task.is_err());
    let n = std::sync::atomic::AtomicUsize::new(0);
    w.run(8, &|_| {
        n.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    });
    assert_eq!(n.into_inner(), 8);
}

#[test]
fn a_section_runs_on_its_width_whether_the_workers_spin_or_sleep() {
    use rspool::{Pool, Workers};
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::time::{Duration, Instant};
    for spin in [Duration::ZERO, Duration::from_millis(50)] {
        let w = Workers::with_spin(8, spin).unwrap();
        for round in 0..100 {
            let width = 2 + round % 7;
            let here = AtomicUsize::new(0);
            let together = AtomicUsize::new(0);
            w.run_width(width, width, &|_| {
                here.fetch_add(1, Ordering::SeqCst);
                let t = Instant::now();
                while here.load(Ordering::SeqCst) < width && t.elapsed() < Duration::from_secs(5) {
                    std::hint::spin_loop();
                }
                if here.load(Ordering::SeqCst) == width {
                    together.fetch_add(1, Ordering::SeqCst);
                }
            });
            assert_eq!(together.into_inner(), width, "spin {spin:?}, round {round}");
        }
    }
}

#[test]
fn a_section_runs_on_at_most_its_width() {
    use rspool::{Pool, Workers};
    use std::collections::HashSet;
    use std::sync::Mutex;
    use std::time::{Duration, Instant};
    let w = Workers::new(8).unwrap();
    for width in 2..=8 {
        for _ in 0..20 {
            let threads = Mutex::new(HashSet::new());
            w.run_width(32, width, &|_| {
                threads.lock().unwrap().insert(std::thread::current().id());
                let t = Instant::now();
                while t.elapsed() < Duration::from_micros(20) {
                    std::hint::spin_loop();
                }
            });
            let ran_on = threads.into_inner().unwrap().len();
            assert!(ran_on <= width, "width {width} ran on {ran_on} threads");
        }
    }
}

#[test]
fn a_thread_waiting_for_its_section_runs_the_pieces_of_another() {
    use rspool::{Pool, Workers};
    use std::sync::atomic::{AtomicBool, Ordering::SeqCst};
    use std::time::{Duration, Instant};
    let w = Workers::new(2).unwrap();
    let caller = std::thread::current().id();
    let seen = |flag: &AtomicBool| {
        let t = Instant::now();
        while !flag.load(SeqCst) && t.elapsed() < Duration::from_secs(5) {
            std::hint::spin_loop();
        }
        flag.load(SeqCst)
    };
    let (worker_in_outer, caller_in_inner) = (AtomicBool::new(false), AtomicBool::new(false));
    let (outer_shared, inner_shared) = (AtomicBool::new(false), AtomicBool::new(false));
    w.run_width(2, 2, &|_| {
        if std::thread::current().id() == caller {
            outer_shared.store(seen(&worker_in_outer), SeqCst);
            return;
        }
        worker_in_outer.store(true, SeqCst);
        w.run_width(2, 2, &|_| {
            if std::thread::current().id() == caller {
                caller_in_inner.store(true, SeqCst);
            } else {
                inner_shared.store(seen(&caller_in_inner), SeqCst);
            }
        });
    });
    assert!(outer_shared.into_inner(), "the worker took a seat");
    assert!(
        inner_shared.into_inner(),
        "the caller, waiting for its section, ran a piece of the worker's"
    );
}

#[test]
fn a_section_returns_only_after_its_helpers_left_it() {
    use rspool::{Pool, Workers};
    use std::sync::atomic::{AtomicUsize, Ordering};
    let w = Workers::with_spin(3, std::time::Duration::ZERO).unwrap();
    let callers = 3;
    let rounds = 20;
    let n = AtomicUsize::new(0);
    std::thread::scope(|s| {
        for c in 0..callers {
            let (w, n) = (&w, &n);
            s.spawn(move || {
                for r in 0..rounds {
                    w.run_width(3, 2 + (c + r) % 2, &|_| {
                        w.run_width(2, 2, &|_| {
                            n.fetch_add(1, Ordering::Relaxed);
                        });
                    });
                }
            });
        }
    });
    assert_eq!(n.into_inner(), callers * rounds * 3 * 2);
}
