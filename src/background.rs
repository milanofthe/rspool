//! Background jobs: long work that must not hold up the sections of a
//! solve (a compile of tens to hundreds of milliseconds).
//!
//! A job runs on the pool lent where it is submitted, on a thread of the
//! pool that has no piece of a section to run ([`Pool::background`]). The
//! jobs and the sections together therefore never take more threads than
//! the pool has, and the number of threads a host lends is the number the
//! process runs on. On [`Workers`](crate::Workers) at most a share of the
//! threads runs jobs at once ([`BACKGROUND_SHARE`]), so that a burst of
//! jobs never takes every thread the host gave. Where nothing is lent, or
//! the pool has no thread to spare, a job runs at once on the thread that
//! submits it, so that thread must not hold anything the job takes.
//!
//! A thread runs one job at a time, start to end. The pieces of a [`map`]
//! in a job are claimed by the thread that runs the job and by the threads
//! of the pool that take its helpers, which go ahead of the queued jobs. A
//! thread whose pieces are all claimed waits only for the pieces in flight,
//! so the depth of its stack does not depend on how many jobs are queued.
//!
//! A [`map`] outside a job has a caller that waits for it: its pieces run on
//! the pool lent to that caller, as wide as the pieces go, or serially where
//! nothing is lent.
//!
//! [`BACKGROUND_SHARE`]: crate::constants::BACKGROUND_SHARE

use std::any::Any;
use std::cell::RefCell;
use std::collections::BTreeSet;
use std::panic::{catch_unwind, resume_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, Weak};

use crate::{lock_ignoring_poison, Disjoint, Origin, Pool};

/// Run `job` in the background on the pool lent here, after the jobs
/// submitted before it, or at once on this thread where nothing is lent or
/// the pool has no thread to spare. A job that needs another's result is
/// submitted by it, or does that work itself. A panic in the job is caught
/// and ends only the job. The job runs in the scope `background` under the
/// rsprobe node current where it was submitted.
pub fn submit(job: impl FnOnce() + Send + 'static) {
    let node = rsprobe::current();
    let finished = {
        let mut s = lock();
        let seq = s.next_seq;
        s.next_seq += 1;
        s.unfinished.insert(seq);
        Finished(seq)
    };
    let lent = crate::current().map(|l| l.pool);
    let pool = lent.as_ref().map(Arc::downgrade);
    let job = move || {
        let _finished = finished;
        let _node = node.enter();
        let _s = rsprobe::scope!("background");
        let _in_job = InJob::enter(pool);
        let _ = catch_unwind(AssertUnwindSafe(job));
    };
    match lent {
        Some(pool) => pool.background(Box::new(job), false),
        None => job(),
    }
}

/// Wait until every job submitted before this call has run.
pub fn drain() {
    let s = lock();
    let before = s.next_seq;
    let waiting = |s: &mut State| s.unfinished.first().is_some_and(|&q| q < before);
    drop(
        DONE.wait_while(s, waiting)
            .unwrap_or_else(|e| e.into_inner()),
    );
}

/// `f(i)` for `i` in `0..n`, in order: in a job on the threads of its pool
/// that take its helpers, else on the threads the caller holds. A panic of
/// a piece reaches the caller once the pieces in flight are done.
pub fn map<T: Send>(n: usize, f: impl Fn(usize) -> T + Sync) -> Vec<T> {
    if n < 2 {
        return (0..n).map(f).collect();
    }
    let Some(pool) = JOB_POOL.with(|p| p.borrow().as_ref().and_then(Weak::upgrade)) else {
        return crate::map(n, crate::Work::ns(f64::INFINITY), f);
    };
    let mut out = Vec::with_capacity(n);
    let slots = Disjoint::new(&mut out.spare_capacity_mut()[..n]);
    let piece = |i: usize| {
        let r = f(i);
        // SAFETY: each index in `0..n` is claimed at most once via `section.next`.
        unsafe { slots.range(i..i + 1)[0].write(r) };
    };
    let piece: &(dyn Fn(usize) + Sync) = &piece;
    // SAFETY: the piece is called only for an index claimed below `n`, and
    // `WaitActive` ensures this function returns or unwinds only after every
    // helper has left `Section::claim`, so the borrow outlives every call.
    let piece: *const (dyn Fn(usize) + Sync + 'static) = unsafe { std::mem::transmute(piece) };
    let section = Arc::new(Section {
        next: AtomicUsize::new(0),
        n,
        piece,
        active: AtomicUsize::new(0),
        panic: Mutex::new(None),
        left: Mutex::new(()),
        none_active: Condvar::new(),
        origin: Origin::here(),
        pool: Arc::downgrade(&pool),
    });
    struct WaitActive<'a>(&'a Section);
    impl Drop for WaitActive<'_> {
        fn drop(&mut self) {
            self.0.next.fetch_max(self.0.n, Ordering::SeqCst);
            let mut g = lock_ignoring_poison(&self.0.left);
            while self.0.active.load(Ordering::SeqCst) > 0 {
                g = self
                    .0
                    .none_active
                    .wait(g)
                    .unwrap_or_else(|e| e.into_inner());
            }
        }
    }
    let wait = WaitActive(&section);
    for _ in 1..n.min(pool.threads()) {
        let helper = section.clone();
        pool.background(Box::new(move || helper.help()), true);
    }
    section.claim();
    drop(wait);
    if let Some(p) = lock_ignoring_poison(&section.panic).take() {
        resume_unwind(p);
    }
    // SAFETY: every slot `0..n` was written above and no piece panicked.
    unsafe { out.set_len(n) };
    out
}

struct Section {
    next: AtomicUsize,
    n: usize,
    piece: *const (dyn Fn(usize) + Sync + 'static),
    active: AtomicUsize,
    panic: Mutex<Option<Box<dyn Any + Send>>>,
    left: Mutex<()>,
    none_active: Condvar,
    origin: Origin,
    pool: Weak<dyn Pool>,
}

// SAFETY: the piece behind the pointer is `Sync` and is called only for an
// index claimed below `n`. A helper counts itself `active` before it claims,
// and `WaitActive` guarantees `map` returns or unwinds only once `next >= n`
// and no helper is active, so no call outlives the piece. A helper that runs
// after that finds every index claimed and never calls it.
unsafe impl Send for Section {}
unsafe impl Sync for Section {}

impl Section {
    fn claim(&self) {
        let claimed = catch_unwind(AssertUnwindSafe(|| loop {
            let i = self.next.fetch_add(1, Ordering::SeqCst);
            if i >= self.n {
                break;
            }
            // SAFETY: `i` is claimed below `n` (see `Section`).
            unsafe { (*self.piece)(i) };
        }));
        if let Err(p) = claimed {
            self.next.fetch_max(self.n, Ordering::SeqCst);
            let rejected = {
                let mut guard = lock_ignoring_poison(&self.panic);
                if guard.is_none() {
                    *guard = Some(p);
                    None
                } else {
                    Some(p)
                }
            };
            if let Some(p) = rejected {
                let _ = catch_unwind(AssertUnwindSafe(|| drop(p)));
            }
        }
    }

    fn help(&self) {
        self.active.fetch_add(1, Ordering::SeqCst);
        struct Leave<'a>(&'a Section);
        impl Drop for Leave<'_> {
            fn drop(&mut self) {
                self.0.active.fetch_sub(1, Ordering::SeqCst);
                let _g = lock_ignoring_poison(&self.0.left);
                self.0.none_active.notify_all();
            }
        }
        let _leave = Leave(self);
        let pool = Some(self.pool.clone());
        self.origin.run(|| {
            let _in_job = InJob::enter(pool);
            self.claim();
        });
    }
}

thread_local! {
    static JOB_POOL: RefCell<Option<Weak<dyn Pool>>> = const { RefCell::new(None) };
}

struct InJob(Option<Weak<dyn Pool>>);

impl InJob {
    fn enter(pool: Option<Weak<dyn Pool>>) -> InJob {
        InJob(JOB_POOL.with(|p| p.replace(pool)))
    }
}

impl Drop for InJob {
    fn drop(&mut self) {
        let outer = self.0.take();
        JOB_POOL.with(|p| *p.borrow_mut() = outer);
    }
}

struct Finished(u64);

impl Drop for Finished {
    fn drop(&mut self) {
        lock().unfinished.remove(&self.0);
        DONE.notify_all();
    }
}

struct State {
    next_seq: u64,
    unfinished: BTreeSet<u64>,
}

fn lock() -> MutexGuard<'static, State> {
    lock_ignoring_poison(&STATE)
}

static STATE: Mutex<State> = Mutex::new(State {
    next_seq: 0,
    unfinished: BTreeSet::new(),
});
static DONE: Condvar = Condvar::new();

#[cfg(test)]
mod tests {
    use super::{drain, map, submit};
    use crate::constants::BACKGROUND_SHARE;
    use crate::{install, Pool, Workers};
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::SeqCst};
    use std::sync::Arc;

    const PIECES: usize = 1000;
    const THREADS: usize = 4;

    fn workers() -> Arc<dyn Pool> {
        Arc::new(Workers::new(THREADS).expect("the workers start"))
    }

    fn here_and_in_a_job(check: fn()) {
        check();
        let (done, checked) = std::sync::mpsc::channel();
        let pool = workers();
        install(pool.clone(), || {
            submit(move || {
                check();
                let _ = done.send(());
            })
        });
        drain();
        assert!(checked.try_recv().is_ok(), "the check failed in a job");
    }

    #[test]
    fn map_keeps_the_order_of_its_pieces() {
        here_and_in_a_job(|| assert_eq!(map(PIECES, |i| i), (0..PIECES).collect::<Vec<_>>()));
    }

    #[test]
    fn map_raises_a_panic_of_a_piece_on_the_caller() {
        here_and_in_a_job(|| {
            let raised = std::panic::catch_unwind(|| map(PIECES, |i| assert!(i != PIECES / 2)));
            assert!(raised.is_err());
            assert_eq!(map(PIECES, |i| i).len(), PIECES);
        });
    }

    #[test]
    fn jobs_run_on_the_lent_threads_and_never_on_more_than_their_share() {
        static RUNNING: AtomicUsize = AtomicUsize::new(0);
        static MOST: AtomicUsize = AtomicUsize::new(0);
        let jobs = 2 * THREADS;
        let caller = std::thread::current().id();
        let (ran_on, ids) = std::sync::mpsc::channel();
        let pool = workers();
        install(pool.clone(), || {
            for _ in 0..jobs {
                let ran_on = ran_on.clone();
                submit(move || {
                    MOST.fetch_max(RUNNING.fetch_add(1, SeqCst) + 1, SeqCst);
                    std::thread::sleep(std::time::Duration::from_millis(2));
                    RUNNING.fetch_sub(1, SeqCst);
                    let _ = ran_on.send(std::thread::current().id());
                });
            }
        });
        drop(pool);
        let ids: Vec<_> = ids.try_iter().collect();
        assert_eq!(ids.len(), jobs);
        assert!(
            ids.iter().all(|&id| id != caller),
            "a job ran on the caller"
        );
        assert!(MOST.load(SeqCst) <= THREADS / BACKGROUND_SHARE);
    }

    #[test]
    fn a_job_runs_at_once_where_nothing_is_lent() {
        let ran = Arc::new(AtomicBool::new(false));
        let flag = ran.clone();
        submit(move || flag.store(true, SeqCst));
        assert!(ran.load(SeqCst));
    }
}
