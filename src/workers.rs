//! A pool of threads that steal work, kept awake across the short serial
//! stretches between sections.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicIsize, AtomicPtr, AtomicUsize, Ordering::SeqCst};
use std::sync::{Arc, Condvar, Mutex};

use crate::constants::{BACKGROUND_SHARE, SPIN, SPIN_YIELD_EVERY};
use crate::{lock_ignoring_poison, Dispatch, Line, Origin, Piece, Pool, Spawn};

/// A pool of threads that steal work: `threads - 1` workers and the thread
/// that starts a section, which takes part in it. A section runs on as
/// many of them as it asks for ([`Pool::run_width`]); what that costs is
/// measured once, when they start ([`Pool::dispatch`]).
///
/// A section is published once, in the slot of the thread that opens it,
/// with a seat for each thread beyond the calling one; a thread that takes
/// a seat claims pieces from the section's cursor until none is left. The
/// sides of a `join` and the tasks of a `scope` go to queues: every worker
/// has one of its own, the threads outside the pool share one. A thread
/// looking for work takes the newest of its own queue, else the oldest of
/// another queue, waiting for that queue's lock where another thread holds
/// it, else a seat of an open section, its own slot's first. A queued job
/// goes ahead of a seat because a section's caller runs its pieces itself
/// and closes its seats when they are claimed, while a queued task waits
/// for a thread. A
/// thread waiting for its section to finish keeps taking work meanwhile, so
/// sections nest on the pool: what a piece of work opens, the waiting
/// threads run. A waiting thread takes a seat only where the workers
/// looking for work do not cover the open seats, so that a caller returns
/// late from its section only where no worker was there to take the seat.
///
/// After the work runs out the workers keep looking for [`SPIN`] (as
/// OpenMP's active wait), then sleep until work comes; so the stages of a
/// solve, a few tens of microseconds apart, reach awake workers, and an idle
/// pool costs nothing. A sleeping worker is woken only for work the workers
/// looking for it do not cover, so a pool wider than its sections keeps
/// about as many workers awake as the sections take. Every thread that
/// finds work uncovered, the one that opens it and every worker it wakes,
/// wakes sleepers one after the other until none is uncovered, so the wakes
/// of a wide section run on several threads at once.
///
/// A worker that finds no piece of a section takes the next
/// [background job](Pool::background), and at most the threads over
/// [`BACKGROUND_SHARE`] run jobs at once. A pool that is dropped runs the
/// jobs still queued before its workers end.
pub struct Workers {
    shared: Arc<Shared>,
    threads: usize,
    handles: Vec<std::thread::JoinHandle<()>>,
    dispatch: Dispatch,
}

#[derive(Clone, Copy)]
struct Job {
    data: *const (),
    run: unsafe fn(*const ()),
}

// SAFETY: a job's data is the frame or the box of a call that returns only once the job ran: a side of a `join`, a task of a scope, or a section whose seat the job holds.
unsafe impl Send for Job {}

impl Job {
    unsafe fn execute(self) {
        unsafe { (self.run)(self.data) }
    }
}

struct Shared {
    queues: Vec<Mutex<VecDeque<Job>>>,
    open: Line<Open>,
    idle: Line<Idle>,
    slots: Vec<Line<Slot>>,
    shutdown: AtomicBool,
    spin: std::time::Duration,
    jobs: Mutex<VecDeque<crate::Job>>,
    jobs_queued: AtomicUsize,
    jobs_running: AtomicUsize,
    jobs_at_once: usize,
}

const OUTSIDE_QUEUE: usize = 0;

thread_local! {
    static WORKER: std::cell::Cell<Option<(*const Shared, usize)>> =
        const { std::cell::Cell::new(None) };
}

struct Open {
    queued: AtomicIsize,
    seats: AtomicUsize,
}

struct Idle {
    spinning: AtomicUsize,
    sleepers: AtomicUsize,
    woken: Mutex<usize>,
    wake: Condvar,
}

struct Slot {
    newest: AtomicPtr<Section<'static>>,
    readers: AtomicUsize,
    links: Mutex<()>,
}

impl Shared {
    fn own(&self) -> usize {
        match WORKER.with(|w| w.get()) {
            Some((p, k)) if std::ptr::eq(p, self) => k,
            _ => OUTSIDE_QUEUE,
        }
    }

    fn push(&self, job: Job) {
        lock_ignoring_poison(&self.queues[self.own()]).push_back(job);
        self.open.queued.fetch_add(1, SeqCst);
        self.wake_uncovered();
    }

    fn retract(&self, job: Job) -> bool {
        let mut q = lock_ignoring_poison(&self.queues[self.own()]);
        let at = q.iter().rposition(|j| std::ptr::eq(j.data, job.data));
        let found = at.and_then(|i| q.remove(i)).is_some();
        drop(q);
        if found {
            self.open.queued.fetch_sub(1, SeqCst);
        }
        found
    }

    fn publish(&self, section: &Section<'_>) -> &Slot {
        let slot = &self.slots[self.own()];
        self.open
            .seats
            .fetch_add(section.seats.load(SeqCst), SeqCst);
        {
            let _links = lock_ignoring_poison(&slot.links);
            section.older.store(slot.newest.load(SeqCst), SeqCst);
            slot.newest.store(section.erased(), SeqCst);
        }
        self.wake_uncovered();
        slot
    }

    fn close(&self, slot: &Slot, section: &Section<'_>, seats: usize) -> usize {
        let open = section.seats.swap(0, SeqCst);
        self.open.seats.fetch_sub(open, SeqCst);
        let _links = lock_ignoring_poison(&slot.links);
        let (me, older) = (section.erased(), section.older.load(SeqCst));
        if slot.newest.load(SeqCst) == me {
            slot.newest.store(older, SeqCst);
        } else {
            let mut at = slot.newest.load(SeqCst);
            // SAFETY: a caller unlinks its section under `links` before it returns, so under `links` every section in the list is alive.
            while let Some(s) = unsafe { at.as_ref() } {
                if s.older.load(SeqCst) == me {
                    s.older.store(older, SeqCst);
                    break;
                }
                at = s.older.load(SeqCst);
            }
        }
        seats - open
    }

    fn seat(&self, slot: &Slot) -> Option<Job> {
        if slot.newest.load(SeqCst).is_null() {
            return None;
        }
        slot.readers.fetch_add(1, SeqCst);
        let mut at = slot.newest.load(SeqCst);
        let mut seated = None;
        // SAFETY: the lifetime of a section on its caller's stack. The caller
        // links it into the slot of its thread's queue, which holds the
        // sections whose seats are open, newest first, and unlinks it under
        // `links` once its own claims reach the last piece. A thread reads a
        // section reached through the list only while it counts in `readers`,
        // and takes a seat by a decrement of the section's `seats` there. The
        // caller sets `seats` to zero, which fixes the seats taken, unlinks the
        // section, and returns only once it has seen `readers` at zero and as
        // many helpers `left` as seats were taken. A thread that read the
        // section without a seat counted in `readers` until it stopped, so it
        // has stopped by then, and a helper's increment of `left` is its last
        // touch.
        //
        // `readers` also counts the threads that read other sections of the
        // slot, the slot of the threads outside the pool included. Each counts
        // for one walk of the list, at most as long as the sections open in
        // the slot, so a caller returns late by such a walk, or by the time a
        // thread stays preempted inside it. With 8 threads on 2 cores, nested
        // sections of 5 us pieces, these waits took 0.6 ms of a 0.66 s run,
        // and the waits for helpers to leave 350 ms.
        while let Some(s) = unsafe { at.as_ref() } {
            if s.take_seat() {
                seated = Some(Job {
                    data: at as *const (),
                    run: Section::help,
                });
                break;
            }
            at = s.older.load(SeqCst);
        }
        slot.readers.fetch_sub(1, SeqCst);
        if seated.is_some() {
            self.open.seats.fetch_sub(1, SeqCst);
        }
        seated
    }

    fn find(&self, waiting: bool) -> Option<Job> {
        let own = self.own();
        let n = self.queues.len();
        let pop = |q: usize| {
            if self.open.queued.load(SeqCst) == 0 {
                return None;
            }
            // https://github.com/milanofthe/rspool/issues/40 (1.4): a thief waits for a held lock.
            let mut queue = lock_ignoring_poison(&self.queues[q]);
            let job = match q == own {
                true => queue.pop_back(),
                false => queue.pop_front(),
            };
            drop(queue);
            let job = job?;
            self.open.queued.fetch_sub(1, SeqCst);
            Some(job)
        };
        let seats_open = || self.open.seats.load(SeqCst) > 0 && (!waiting || self.uncovered());
        // https://github.com/milanofthe/rspool/issues/40 (1.4)
        pop(own)
            .or_else(|| (1..n).find_map(|d| pop((own + d) % n)))
            .or_else(|| {
                seats_open()
                    .then(|| (0..n).find_map(|d| self.seat(&self.slots[(own + d) % n])))
                    .flatten()
            })
    }

    fn uncovered(&self) -> bool {
        let seats = self.open.seats.load(SeqCst) as isize;
        self.open.queued.load(SeqCst) + seats > self.idle.spinning.load(SeqCst) as isize
    }

    fn wake(&self, needed: impl Fn() -> bool) -> bool {
        if self.idle.sleepers.load(SeqCst) == 0 || !needed() {
            return false;
        }
        let mut woken = lock_ignoring_poison(&self.idle.woken);
        if self.idle.sleepers.load(SeqCst) == 0 || !needed() {
            return false;
        }
        self.idle.sleepers.fetch_sub(1, SeqCst);
        self.idle.spinning.fetch_add(1, SeqCst);
        *woken += 1;
        drop(woken);
        self.idle.wake.notify_one();
        true
    }

    fn wake_uncovered(&self) {
        while self.wake(|| self.uncovered()) {}
    }

    fn stop_looking(&self) {
        self.idle.spinning.fetch_sub(1, SeqCst);
        self.wake_uncovered();
    }

    fn take_job(&self, at_once: usize) -> Option<crate::Job> {
        if self.jobs_queued.load(SeqCst) == 0 {
            return None;
        }
        let mut jobs = lock_ignoring_poison(&self.jobs);
        if jobs.is_empty() || self.jobs_running.load(SeqCst) >= at_once {
            return None;
        }
        self.jobs_running.fetch_add(1, SeqCst);
        self.jobs_queued.fetch_sub(1, SeqCst);
        jobs.pop_front()
    }

    fn job_due(&self) -> bool {
        self.jobs_running.load(SeqCst) < self.jobs_at_once && self.jobs_queued.load(SeqCst) > 0
    }

    fn run_job(&self, job: crate::Job) {
        let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(job));
        self.jobs_running.fetch_sub(1, SeqCst);
        self.wake(|| self.job_due());
    }

    fn wait_until(&self, done: impl Fn() -> bool) {
        let mut idle = 0u32;
        while !done() {
            match self.find(true) {
                // SAFETY: the call that owns a job's data returns only once the job ran.
                Some(job) => unsafe { job.execute() },
                None => {
                    idle += 1;
                    if idle.is_multiple_of(SPIN_YIELD_EVERY) {
                        std::thread::yield_now();
                    } else {
                        std::hint::spin_loop();
                    }
                }
            }
        }
    }

    fn sleep(&self) -> bool {
        let mut woken = lock_ignoring_poison(&self.idle.woken);
        self.idle.spinning.fetch_sub(1, SeqCst);
        self.idle.sleepers.fetch_add(1, SeqCst);
        loop {
            if *woken > 0 {
                *woken -= 1;
                return true;
            }
            let due = self.open.queued.load(SeqCst) > 0 || self.open.seats.load(SeqCst) > 0;
            if due || self.job_due() || self.shutdown.load(SeqCst) {
                self.idle.sleepers.fetch_sub(1, SeqCst);
                self.idle.spinning.fetch_add(1, SeqCst);
                return false;
            }
            woken = self
                .idle
                .wake
                .wait(woken)
                .unwrap_or_else(|e| e.into_inner());
        }
    }

    fn work(&self, k: usize) {
        WORKER.with(|w| w.set(Some((self as *const Shared, k))));
        let mut since = rsprobe::Instant::now();
        let mut idle = 0u32;
        self.idle.spinning.fetch_add(1, SeqCst);
        loop {
            if self.shutdown.load(SeqCst) {
                while let Some(job) = self.take_job(usize::MAX) {
                    self.run_job(job);
                }
                return;
            }
            if let Some(job) = self.find(false) {
                self.stop_looking();
                // SAFETY: the call that owns a job's data returns only once the job ran.
                unsafe { job.execute() };
                self.idle.spinning.fetch_add(1, SeqCst);
                since = rsprobe::Instant::now();
                continue;
            }
            if let Some(job) = self.take_job(self.jobs_at_once) {
                self.stop_looking();
                self.run_job(job);
                self.idle.spinning.fetch_add(1, SeqCst);
                since = rsprobe::Instant::now();
                continue;
            }
            if since.elapsed() < self.spin {
                idle += 1;
                if idle.is_multiple_of(SPIN_YIELD_EVERY) {
                    std::thread::yield_now();
                } else {
                    std::hint::spin_loop();
                }
                continue;
            }
            if self.sleep() {
                self.wake_uncovered();
            }
            since = rsprobe::Instant::now();
        }
    }
}

type Panic = Mutex<Option<Box<dyn std::any::Any + Send>>>;

fn catch(slot: &Panic, f: impl FnOnce()) {
    if let Err(p) = std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)) {
        lock_ignoring_poison(slot).get_or_insert(p);
    }
}

fn resume(slot: Panic) {
    if let Some(p) = slot.into_inner().unwrap_or_else(|e| e.into_inner()) {
        std::panic::resume_unwind(p);
    }
}

struct Section<'a> {
    f: &'a Piece<'a>,
    n: usize,
    next: Line<AtomicUsize>,
    seats: Line<AtomicUsize>,
    left: AtomicUsize,
    older: AtomicPtr<Section<'static>>,
    panic: Panic,
    origin: Origin,
}

impl Section<'_> {
    fn erased(&self) -> *mut Section<'static> {
        self as *const Section<'_> as *mut Section<'static>
    }

    fn take_seat(&self) -> bool {
        let mut open = self.seats.load(SeqCst);
        while open > 0 {
            match self
                .seats
                .compare_exchange_weak(open, open - 1, SeqCst, SeqCst)
            {
                Ok(_) => return true,
                Err(now) => open = now,
            }
        }
        false
    }

    fn take(&self) {
        loop {
            let i = self.next.fetch_add(1, SeqCst);
            if i >= self.n {
                return;
            }
            catch(&self.panic, || (self.f)(i));
        }
    }

    unsafe fn help(data: *const ()) {
        // SAFETY: `data` is a section whose seat this helper holds, so it lives until this helper's increment of `left`, the last touch (see `Shared::seat`).
        let section = unsafe { &*(data as *const Section<'_>) };
        section.origin.run(|| section.take());
        section.left.fetch_add(1, SeqCst);
    }
}

struct SideJob<'a> {
    f: Mutex<Option<&'a mut (dyn FnMut() + Send)>>,
    done: AtomicBool,
    panic: Panic,
    origin: Origin,
}

impl SideJob<'_> {
    fn call_once(&self) {
        if let Some(f) = lock_ignoring_poison(&self.f).take() {
            catch(&self.panic, f);
        }
    }

    unsafe fn run(data: *const ()) {
        // SAFETY: `data` is a `SideJob` that its `join` waits for, so it lives until `done` is set, the last touch.
        let job = unsafe { &*(data as *const SideJob<'_>) };
        job.origin.run(|| job.call_once());
        job.done.store(true, SeqCst);
    }
}

struct ScopeJob<'p> {
    shared: &'p Shared,
    open: AtomicUsize,
    panic: Panic,
}

struct TaskJob<'s> {
    scope: *const ScopeJob<'s>,
    task: Box<dyn FnOnce(&dyn Spawn<'s>) + Send + 's>,
    origin: Origin,
}

impl<'s> Spawn<'s> for ScopeJob<'s> {
    fn spawn(&self, task: Box<dyn FnOnce(&dyn Spawn<'s>) + Send + 's>) {
        self.open.fetch_add(1, SeqCst);
        let boxed = Box::new(TaskJob {
            scope: self as *const ScopeJob<'s>,
            task,
            origin: Origin::here(),
        });
        self.shared.push(Job {
            data: Box::into_raw(boxed) as *const (),
            run: TaskJob::run,
        });
    }
}

impl TaskJob<'_> {
    unsafe fn run(data: *const ()) {
        // SAFETY: `data` is a boxed `TaskJob` from `spawn`, taken from its queue once.
        let TaskJob {
            scope,
            task,
            origin,
        } = *unsafe { Box::from_raw(data as *mut TaskJob<'_>) };
        // SAFETY: the scope waits for this task, so it lives until `open` is decremented, the last touch.
        let scope = unsafe { &*scope };
        origin.run(|| catch(&scope.panic, || task(scope)));
        scope.open.fetch_sub(1, SeqCst);
    }
}

impl Workers {
    /// A pool of `threads` threads (the caller one of them), waiting
    /// [`SPIN`] for work before they sleep.
    ///
    /// # Errors
    /// The error of [`std::thread::Builder::spawn`] if a worker thread cannot
    /// be started. The workers started before it are shut down and joined.
    pub fn new(threads: usize) -> std::io::Result<Self> {
        Self::with_spin(threads, SPIN)
    }

    /// [`new`](Self::new) with the workers waiting `spin` for work.
    ///
    /// # Errors
    /// As [`new`](Self::new).
    pub fn with_spin(threads: usize, spin: std::time::Duration) -> std::io::Result<Self> {
        let threads = threads.max(1);
        let shared = Arc::new(Shared {
            queues: (0..threads).map(|_| Mutex::new(VecDeque::new())).collect(),
            open: Line(Open {
                queued: AtomicIsize::new(0),
                seats: AtomicUsize::new(0),
            }),
            idle: Line(Idle {
                spinning: AtomicUsize::new(0),
                sleepers: AtomicUsize::new(0),
                woken: Mutex::new(0),
                wake: Condvar::new(),
            }),
            slots: (0..threads)
                .map(|_| {
                    Line(Slot {
                        newest: AtomicPtr::new(std::ptr::null_mut()),
                        readers: AtomicUsize::new(0),
                        links: Mutex::new(()),
                    })
                })
                .collect(),
            shutdown: AtomicBool::new(false),
            spin,
            jobs: Mutex::new(VecDeque::new()),
            jobs_queued: AtomicUsize::new(0),
            jobs_running: AtomicUsize::new(0),
            jobs_at_once: (threads / BACKGROUND_SHARE).max(1),
        });
        let mut w = Workers {
            shared,
            threads,
            handles: Vec::with_capacity(threads - 1),
            dispatch: Dispatch::never(),
        };
        for k in 1..threads {
            let sh = w.shared.clone();
            let handle = std::thread::Builder::new()
                .name(format!("rspool-worker-{k}"))
                .spawn(move || sh.work(k))?;
            w.handles.push(handle);
        }
        let measured = Dispatch::measure(threads, &|k, piece| w.run_width(k, k, piece));
        w.dispatch = measured;
        Ok(w)
    }
}

impl Pool for Workers {
    fn threads(&self) -> usize {
        self.threads
    }

    fn run(&self, n: usize, f: &(dyn Fn(usize) + Sync)) {
        self.run_width(n, self.threads, f)
    }

    fn dispatch(&self) -> Dispatch {
        self.dispatch.clone()
    }

    fn run_width(&self, n: usize, width: usize, f: &(dyn Fn(usize) + Sync)) {
        let width = width.min(self.threads);
        if width < 2 || n < 2 {
            (0..n).for_each(f);
            return;
        }
        let sh = &*self.shared;
        let helpers = (n - 1).min(width - 1);
        let section = Section {
            f,
            n,
            next: Line(AtomicUsize::new(0)),
            seats: Line(AtomicUsize::new(helpers)),
            left: AtomicUsize::new(0),
            older: AtomicPtr::new(std::ptr::null_mut()),
            panic: Mutex::new(None),
            origin: Origin::here(),
        };
        let slot = sh.publish(&section);
        section.take();
        let mut wait_start_if_recorded = None;
        rsprobe::time!(DEBUG, "wait", {
            wait_start_if_recorded = Some(rsprobe::Instant::now());
            0
        });
        debug_assert!(
            section.next.load(SeqCst) >= n,
            "a piece is left for a helper"
        );
        let taken = sh.close(slot, &section, helpers);
        sh.wait_until(|| slot.readers.load(SeqCst) == 0 && section.left.load(SeqCst) == taken);
        if let Some(t) = wait_start_if_recorded {
            rsprobe::time!(DEBUG, "wait", t.elapsed().as_nanos());
        }
        resume(section.panic);
    }

    fn join(&self, a: &mut (dyn FnMut() + Send), b: &mut (dyn FnMut() + Send)) {
        if self.threads < 2 {
            a();
            b();
            return;
        }
        let sh = &*self.shared;
        let side = SideJob {
            f: Mutex::new(Some(b)),
            done: AtomicBool::new(false),
            panic: Mutex::new(None),
            origin: Origin::here(),
        };
        let job = Job {
            data: &side as *const SideJob<'_> as *const (),
            run: SideJob::run,
        };
        sh.push(job);
        let first: Panic = Mutex::new(None);
        catch(&first, a);
        if sh.retract(job) {
            side.call_once();
        } else {
            sh.wait_until(|| side.done.load(SeqCst));
        }
        resume(first);
        resume(side.panic);
    }

    fn scope<'s>(&self, body: &mut (dyn FnMut(&dyn Spawn<'s>) + Send)) {
        let scope = ScopeJob {
            shared: &self.shared,
            open: AtomicUsize::new(0),
            panic: Mutex::new(None),
        };
        // SAFETY: the tasks borrow nothing that outlives the scope beyond `'s`, and the scope returns only once every task ran.
        let spawn: &ScopeJob<'s> =
            unsafe { std::mem::transmute::<&ScopeJob<'_>, &ScopeJob<'s>>(&scope) };
        catch(&scope.panic, || body(spawn));
        self.shared.wait_until(|| scope.open.load(SeqCst) == 0);
        resume(scope.panic);
    }

    fn background(&self, job: crate::Job, ahead: bool) {
        if self.handles.is_empty() {
            return job();
        }
        let sh = &*self.shared;
        {
            let mut jobs = lock_ignoring_poison(&sh.jobs);
            match ahead {
                true => jobs.push_front(job),
                false => jobs.push_back(job),
            }
            sh.jobs_queued.fetch_add(1, SeqCst);
        }
        sh.wake(|| sh.job_due());
    }
}

impl Drop for Workers {
    fn drop(&mut self) {
        self.shared.shutdown.store(true, SeqCst);
        {
            let _g = lock_ignoring_poison(&self.shared.idle.woken);
            self.shared.idle.wake.notify_all();
        }
        let here = std::thread::current().id();
        for h in self.handles.drain(..) {
            if h.thread().id() != here {
                let _ = h.join();
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::panic::{catch_unwind, resume_unwind, AssertUnwindSafe};

    fn maybe_panic(at: bool) {
        if at {
            resume_unwind(Box::new(PANIC));
        }
    }

    const PANIC: &str = "a piece of the test";

    #[test]
    fn the_counts_return_to_rest_after_panics_and_callers_outside_the_pool() {
        let w = Workers::with_spin(4, std::time::Duration::ZERO).unwrap();
        let callers = 3;
        let rounds = if cfg!(miri) { 3 } else { 300 };
        std::thread::scope(|s| {
            for c in 0..callers {
                let w = &w;
                s.spawn(move || {
                    for r in 0..rounds {
                        let ran = catch_unwind(AssertUnwindSafe(|| {
                            w.run_width(5, 2 + (c + r) % 3, &|i| {
                                w.run_width(3, 2, &|j| maybe_panic((c + r + i + j) % 7 == 0));
                                w.join(&mut || {}, &mut || maybe_panic((r + i) % 5 == 0));
                                w.scope(&mut |s: &dyn Spawn<'_>| {
                                    s.spawn(Box::new(move |_: &dyn Spawn<'_>| {
                                        maybe_panic((c + i) % 3 == 0)
                                    }));
                                });
                            });
                        }));
                        if let Err(p) = ran {
                            assert_eq!(
                                p.downcast_ref::<&str>(),
                                Some(&PANIC),
                                "a panic of the pool"
                            );
                        }
                    }
                });
            }
        });
        let sh = &*w.shared;
        while sh.idle.sleepers.load(SeqCst) < w.threads - 1 {
            std::thread::yield_now();
        }
        assert_eq!(sh.open.seats.load(SeqCst), 0, "open seats");
        for slot in &sh.slots {
            assert!(slot.newest.load(SeqCst).is_null(), "a section linked");
            assert_eq!(slot.readers.load(SeqCst), 0, "readers");
        }
        assert_eq!(sh.open.queued.load(SeqCst), 0, "queued");
        assert!(sh.queues.iter().all(|q| lock_ignoring_poison(q).is_empty()));
        assert_eq!(sh.idle.spinning.load(SeqCst), 0, "spinning");
        assert_eq!(*lock_ignoring_poison(&sh.idle.woken), 0, "woken");
        assert_eq!(sh.jobs_queued.load(SeqCst), 0, "jobs queued");
        assert_eq!(sh.jobs_running.load(SeqCst), 0, "jobs running");
    }
}
