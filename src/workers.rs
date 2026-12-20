//! A pool of threads that steal work, kept awake across the short serial
//! stretches between sections.

use std::cell::Cell;
use std::collections::VecDeque;
use std::sync::atomic::{
    AtomicBool, AtomicIsize, AtomicPtr, AtomicU64, AtomicUsize, Ordering::SeqCst,
};
use std::sync::{Arc, Condvar, Mutex};

use crate::constants::{BACKGROUND_SHARE, SPIN, SPIN_YIELD_EVERY};
use crate::{lock_ignoring_poison, Dispatch, Lent, Line, Origin, Piece, Pool, Spawn, Task};

/// A pool of threads that steal work: `threads - 1` workers and the thread
/// that starts a section, which takes part in it. A section runs on as
/// many of them as it asks for ([`Pool::run_width`]); what that costs is
/// measured once, when they start ([`Pool::dispatch`]).
///
/// Work is published in an arena: the pool's own, which every thread of the
/// pool may serve, or the arena of a scope ([`Pool::scope`]), which only
/// `width - 1` threads beside the thread that opened it may serve at once,
/// each holding one of its seats (the width at most the share of the thread
/// that opens it). A section is published once, in the
/// arena of the thread that opens it, with a seat for each thread beyond
/// the calling one; a thread that takes a seat claims pieces from the
/// section's cursor until none is left. The sides of a `join` and the tasks
/// of a scope go to the queues of the arena: one per worker, the threads
/// outside the pool share one. A scope's arena is published in the arena
/// it is opened in, as a section is, so the sections, sides, tasks and
/// scopes that its tasks open run on its seats, and the seats bound all of
/// them together. A thread that runs a piece, a side or the work of a
/// scope's arena for the thread that opened it runs in the arenas that
/// thread runs in, on every pool, so that what it opens on another pool
/// goes to the opener's arena there.
///
/// A thread looking for work in an arena takes the newest of its own queue,
/// else the oldest of another queue, waiting for that queue's lock where
/// another thread holds it, else a seat of an open section or arena, its
/// own slot's first. A queued job goes ahead of a seat because a section's
/// caller runs its pieces itself and closes its seats when they are
/// claimed, while a queued task waits for a thread. A thread that holds a seat of a scope's arena looks for
/// work there alone, and keeps its seat while the scope has work within
/// [`SPIN`]; it returns the seat once the scope's tasks are done or it found
/// no work for that long. A thread waiting for its section, side or scope
/// to finish keeps taking work of the arena it waits in meanwhile, so work
/// nests on the pool: what a piece of work opens, the waiting threads run.
/// A waiting thread takes a seat only where the workers looking for work
/// do not cover the open seats or no other thread can enter the arena, so
/// that a caller returns late from its section only where no worker was
/// there to take the seat.
///
/// After the work runs out the workers keep looking for [`SPIN`] (as
/// OpenMP's active wait), then sleep until work comes; so the stages of a
/// solve, a few tens of microseconds apart, reach awake workers, and an idle
/// pool costs nothing. A sleeping worker is woken only for work the workers
/// looking for it do not cover, so a pool wider than its sections keeps
/// about as many workers awake as the sections take. Every thread that
/// finds work uncovered, the one that opens it and every worker it wakes,
/// wakes sleepers one after the other until none is uncovered, so the wakes
/// of a wide section run on several threads at once. Work in a scope's
/// arena counts as uncovered only beyond the threads that hold its seats
/// and look for work, and only up to the arena's free seats; a thread
/// takes a seat only where the arena offers one.
///
/// A worker that finds no work in the pool's arena takes the next
/// [background job](Pool::background), and at most the threads over
/// [`BACKGROUND_SHARE`] run jobs at once. A thread that holds a seat of a
/// scope runs no job. A pool that is dropped runs the jobs still queued
/// before its workers end.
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

// SAFETY: a job's data is the frame of the `join` that waits for it, which returns only once the job ran.
unsafe impl Send for Job {}

impl Job {
    unsafe fn execute(self) {
        unsafe { (self.run)(self.data) }
    }
}

enum Entry {
    Side(Job),
    Task(Task<'static>, Origin),
}

enum Work {
    Entry(Entry),
    Help(*const Section<'static>),
    Serve(*const Arena),
}

struct Shared {
    root: Arena,
    idle: Line<Idle>,
    shutdown: Line<AtomicBool>,
    spin: std::time::Duration,
    jobs: Mutex<VecDeque<crate::Job>>,
    jobs_queued: Line<AtomicUsize>,
    jobs_running: Line<AtomicUsize>,
    jobs_at_once: usize,
}

struct Queue {
    len: AtomicUsize,
    entries: Mutex<VecDeque<Entry>>,
}

impl Queue {
    fn new() -> Line<Queue> {
        Line(Queue {
            len: AtomicUsize::new(0),
            entries: Mutex::new(VecDeque::new()),
        })
    }
}

fn spin_step(idle: &mut u32) {
    *idle = idle.wrapping_add(1);
    if idle.is_multiple_of(SPIN_YIELD_EVERY) {
        std::thread::yield_now();
    } else {
        std::hint::spin_loop();
    }
}

const OUTSIDE_QUEUE: usize = 0;

thread_local! {
    static WORKER: Cell<Option<(*const Shared, usize)>> = const { Cell::new(None) };
    static IN: Cell<*const In> = const { Cell::new(std::ptr::null()) };
}

struct In {
    sh: *const Shared,
    a: *const Arena,
    outer: *const In,
}

impl In {
    fn here() -> *const In {
        IN.with(Cell::get)
    }

    fn run<R>(frames: *const In, f: impl FnOnce() -> R) -> R {
        struct Leave(*const In);
        impl Drop for Leave {
            fn drop(&mut self) {
                IN.with(|i| i.set(self.0));
            }
        }
        let _leave = Leave(IN.with(|i| i.replace(frames)));
        f()
    }

    fn within<R>(sh: &Shared, a: &Arena, f: impl FnOnce() -> R) -> R {
        let frame = In {
            sh,
            a,
            outer: a.issuer,
        };
        In::run(&frame, f)
    }
}

enum Count {
    Pool {
        queued: AtomicIsize,
        seats: AtomicIsize,
    },
    Scope {
        seats: AtomicIsize,
        state: AtomicU64,
    },
}

const PENDING_BITS: u32 = 32;
const LOOKING_BITS: u32 = 16;
const LOOK: u64 = 1 << PENDING_BITS;
const FREE: u64 = 1 << (PENDING_BITS + LOOKING_BITS);
const BIAS: u64 = 1 << (PENDING_BITS - 1);
const MOST_THREADS: usize = (1 << LOOKING_BITS) - 1;
const _: () = assert!(
    MOST_THREADS as u64 * LOOK < FREE,
    "the looking threads and the free seats of the largest pool fit their counts"
);

fn free(state: u64) -> u64 {
    state / FREE
}

fn looking(state: u64) -> i64 {
    ((state % FREE) / LOOK) as i64
}

fn pending(state: u64) -> i64 {
    (state % LOOK) as i64 - BIAS as i64
}

fn demand(state: u64) -> isize {
    let uncovered = (pending(state) - looking(state)).max(0) as u64;
    free(state).min(uncovered) as isize
}

#[derive(Clone, Copy, PartialEq)]
enum Part {
    Queued,
    Seats,
}

#[repr(C)]
struct Link {
    older: AtomicPtr<Link>,
    kind: Kind,
}

#[derive(Clone, Copy, PartialEq)]
enum Kind {
    Section,
    Arena,
}

impl Link {
    fn new(kind: Kind) -> Link {
        Link {
            older: AtomicPtr::new(std::ptr::null_mut()),
            kind,
        }
    }

    fn of<T>(entry: &T) -> *mut Link {
        entry as *const T as *mut Link
    }
}

#[repr(C)]
struct Arena {
    link: Link,
    queues: Box<[Line<Queue>]>,
    slots: Box<[Line<Slot>]>,
    count: Line<Count>,
    parent: *const Arena,
    seats: u64,
    open: Line<AtomicUsize>,
    panic: Panic,
    lent: *const Lent,
    share: usize,
    issuer: *const In,
}

// SAFETY: `parent` is the arena a scope's arena is published in, which
// outlives it (the scope runs inside work of the parent, which waits for
// it), `lent` is the `Lent` lent where the scope was opened, which the
// call that lends it holds until after the scope returned, and `issuer`
// the frames of the thread that opened it, inside which the scope returns.
// All are only read. The tasks in the queues are `Send`.
unsafe impl Send for Arena {}
// SAFETY: as above.
unsafe impl Sync for Arena {}

struct Idle {
    spinning: Line<AtomicUsize>,
    sleepers: AtomicUsize,
    woken: Mutex<usize>,
    wake: Condvar,
}

struct Slot {
    newest: AtomicPtr<Link>,
    readers: AtomicUsize,
    links: Mutex<()>,
}

impl Slot {
    fn new() -> Line<Slot> {
        Line(Slot {
            newest: AtomicPtr::new(std::ptr::null_mut()),
            readers: AtomicUsize::new(0),
            links: Mutex::new(()),
        })
    }
}

impl Arena {
    fn new(
        threads: usize,
        count: Count,
        parent: *const Arena,
        seats: u64,
        lent: *const Lent,
        share: usize,
        issuer: *const In,
    ) -> Arena {
        Arena {
            link: Link::new(Kind::Arena),
            queues: (0..threads).map(|_| Queue::new()).collect(),
            slots: (0..threads).map(|_| Slot::new()).collect(),
            count: Line(count),
            parent,
            seats,
            open: Line(AtomicUsize::new(0)),
            panic: Mutex::new(None),
            lent,
            share,
            issuer,
        }
    }

    fn queued(&self) -> isize {
        match &*self.count {
            Count::Pool { queued, .. } => queued.load(SeqCst),
            Count::Scope { seats, state } => {
                pending(state.load(SeqCst)) as isize - seats.load(SeqCst)
            }
        }
    }

    fn seats_open(&self) -> bool {
        match &*self.count {
            Count::Pool { seats, .. } | Count::Scope { seats, .. } => seats.load(SeqCst) > 0,
        }
    }

    fn add(&self, d: isize, part: Part) {
        match &*self.count {
            Count::Pool { queued, seats } => {
                match part {
                    Part::Queued => queued,
                    Part::Seats => seats,
                }
                .fetch_add(d, SeqCst);
            }
            Count::Scope { seats, state } => {
                if part == Part::Seats {
                    seats.fetch_add(d, SeqCst);
                }
                let step = d as i64 as u64;
                let old = state.fetch_add(step, SeqCst);
                Self::pass_on(self.parent, demand(old.wrapping_add(step)) - demand(old));
            }
        }
    }

    fn pass_on(parent: *const Arena, d: isize) {
        if d != 0 {
            // SAFETY: the parent outlives its children (see `Arena`).
            unsafe { &*parent }.add(d, Part::Seats);
        }
    }

    fn take_seat(&self) -> bool {
        let Count::Scope { state, .. } = &*self.count else {
            return false;
        };
        let mut old = state.load(SeqCst);
        loop {
            if demand(old) == 0 {
                return false;
            }
            match state.compare_exchange_weak(old, old - FREE, SeqCst, SeqCst) {
                Ok(_) => break,
                Err(now) => old = now,
            }
        }
        Self::pass_on(self.parent, demand(old - FREE) - demand(old));
        true
    }

    fn look(&self, looking: bool) {
        let Count::Scope { state, .. } = &*self.count else {
            return;
        };
        let step = if looking { LOOK } else { LOOK.wrapping_neg() };
        let old = state.fetch_add(step, SeqCst);
        Self::pass_on(self.parent, demand(old.wrapping_add(step)) - demand(old));
    }

    unsafe fn return_seat(arena: *const Arena, looking: bool) {
        // SAFETY: the caller holds a seat, so the arena lives until the increment below gives it back, after which its owner may return; no reference to it but the one to the atomic `state`, which may dangle once the increment is done, lives past that.
        let (parent, count) = unsafe { ((*arena).parent, &(*arena).count.0) };
        let Count::Scope { state, .. } = count else {
            return;
        };
        let step = if looking { FREE - LOOK } else { FREE };
        let old = state.fetch_add(step, SeqCst);
        Self::pass_on(parent, demand(old + step) - demand(old));
    }

    fn free_seats(&self) -> u64 {
        match &*self.count {
            Count::Pool { .. } => self.seats,
            Count::Scope { state, .. } => free(state.load(SeqCst)),
        }
    }

    fn blocked(&self) -> bool {
        let mut at: *const Arena = self;
        // SAFETY: every parent arena outlives its children (see `Arena`).
        while let Some(a) = unsafe { at.as_ref() } {
            if a.free_seats() == 0 {
                return true;
            }
            at = a.parent;
        }
        false
    }

    fn run_task(&self, sh: &Shared, task: Task<'static>, origin: Origin) {
        struct Finish<'a>(&'a AtomicUsize);
        impl Drop for Finish<'_> {
            fn drop(&mut self) {
                self.0.fetch_sub(1, SeqCst);
            }
        }
        let _finish = Finish(&self.open);
        origin.run(|| catch(&self.panic, || task(&Tasks { sh, a: self })));
    }
}

struct Tasks<'a> {
    sh: &'a Shared,
    a: &'a Arena,
}

impl Spawn<'static> for Tasks<'_> {
    fn spawn(&self, task: Task<'static>) {
        self.a.open.fetch_add(1, SeqCst);
        self.sh.push(self.a, Entry::Task(task, Origin::here()));
    }
}

impl Shared {
    fn own(&self) -> usize {
        match WORKER.with(|w| w.get()) {
            Some((p, k)) if std::ptr::eq(p, self) => k,
            _ => OUTSIDE_QUEUE,
        }
    }

    fn here(&self) -> &Arena {
        let mut at = In::here();
        // SAFETY: `IN` and the `outer` links name frames of `In::within` on the stack of this thread or of the thread that issued the work this thread runs (a section's caller, a join's, a scope's opener), set back before the work ends, inside which the issuer waits for it; an arena of a frame lives for the call that owns or serves it, inside which the work that reads it runs.
        while let Some(frame) = unsafe { at.as_ref() } {
            if std::ptr::eq(frame.sh, self) {
                // SAFETY: as above.
                return unsafe { &*frame.a };
            }
            at = frame.outer;
        }
        &self.root
    }

    fn push(&self, a: &Arena, e: Entry) {
        let q = &a.queues[self.own()];
        lock_ignoring_poison(&q.entries).push_back(e);
        q.len.fetch_add(1, SeqCst);
        a.add(1, Part::Queued);
        self.wake_uncovered();
    }

    fn retract(&self, a: &Arena, job: Job) -> bool {
        let slot = &a.queues[self.own()];
        if slot.len.load(SeqCst) == 0 {
            return false;
        }
        let mut q = lock_ignoring_poison(&slot.entries);
        let at = q
            .iter()
            .rposition(|e| matches!(e, Entry::Side(j) if std::ptr::eq(j.data, job.data)));
        let found = at.and_then(|i| q.remove(i)).is_some();
        drop(q);
        if found {
            slot.len.fetch_sub(1, SeqCst);
            a.add(-1, Part::Queued);
        }
        found
    }

    fn publish<'a>(&self, a: &'a Arena, me: *mut Link, seats: usize) -> &'a Slot {
        let slot = &a.slots[self.own()];
        a.add(seats as isize, Part::Seats);
        {
            let _links = lock_ignoring_poison(&slot.links);
            // SAFETY: the caller's section or arena, alive for this call.
            unsafe { &*me }
                .older
                .store(slot.newest.load(SeqCst), SeqCst);
            slot.newest.store(me, SeqCst);
        }
        self.wake_uncovered();
        slot
    }

    fn unlink(&self, slot: &Slot, me: *mut Link) {
        let _links = lock_ignoring_poison(&slot.links);
        // SAFETY: the caller's section or arena, alive for this call.
        let older = unsafe { &*me }.older.load(SeqCst);
        if slot.newest.load(SeqCst) == me {
            slot.newest.store(older, SeqCst);
        } else {
            let mut at = slot.newest.load(SeqCst);
            // SAFETY: an owner unlinks its section or arena under `links` before it returns, so under `links` every link in the list is alive.
            while let Some(l) = unsafe { at.as_ref() } {
                if l.older.load(SeqCst) == me {
                    l.older.store(older, SeqCst);
                    break;
                }
                at = l.older.load(SeqCst);
            }
        }
    }

    fn close(&self, a: &Arena, slot: &Slot, section: &Section<'_>, seats: usize) -> usize {
        let open = section.seats.swap(0, SeqCst);
        a.add(-(open as isize), Part::Seats);
        self.unlink(slot, Link::of(section));
        seats - open
    }

    fn seat(&self, a: &Arena, slot: &Slot) -> Option<Work> {
        if slot.newest.load(SeqCst).is_null() {
            return None;
        }
        slot.readers.fetch_add(1, SeqCst);
        let mut at = slot.newest.load(SeqCst);
        let mut seated = None;
        // SAFETY: a link is the first field of a `repr(C)` section or arena,
        // and the list holds pointers to all of it (`Link::of`), as its
        // `kind` says. The lifetime of a section or a scope's arena on its
        // owner's stack. The owner links it into a slot of the arena it
        // opens it in, which holds the sections and arenas whose seats are
        // open, newest first, and unlinks it under `links` once no more of
        // its seats can be taken (a section's claims reached its last piece,
        // a scope's tasks are done). A thread reads an entry reached through
        // the list only while it counts in `readers`, and takes a seat by a
        // decrement of the section's `seats` or the arena's free seats
        // there. A section's owner sets `seats` to zero, which fixes the
        // seats taken; an arena's owner waits for its work to be done, after
        // which no seat can be taken (a seat is taken only with work
        // pending). The owner unlinks the entry and returns only once it
        // has seen `readers` at zero and every seat taken given back (a
        // section's helpers `left`, an arena's free seats). A thread that
        // read the entry without a seat counted in `readers` until it
        // stopped, so it has stopped by then, and the increment of `left`
        // or of the free seats is a seated thread's last touch.
        //
        // `readers` also counts the threads that read other entries of the
        // slot, the slot of the threads outside the pool included. Each counts
        // for one walk of the list, at most as long as the entries open in
        // the slot, so an owner returns late by such a walk, or by the time a
        // thread stays preempted inside it. With 8 threads on 2 cores, nested
        // sections of 5 us pieces, these waits took 0.6 ms of a 0.66 s run,
        // and the waits for helpers to leave 350 ms.
        while let Some(l) = unsafe { at.as_ref() } {
            match l.kind {
                Kind::Section => {
                    let s = at as *const Section<'static>;
                    if unsafe { &*s }.take_seat() {
                        seated = Some(Work::Help(s));
                        break;
                    }
                }
                Kind::Arena => {
                    let c = at as *const Arena;
                    if unsafe { &*c }.take_seat() {
                        seated = Some(Work::Serve(c));
                        break;
                    }
                }
            }
            at = l.older.load(SeqCst);
        }
        slot.readers.fetch_sub(1, SeqCst);
        if let Some(Work::Help(_)) = seated {
            a.add(-1, Part::Seats);
        }
        seated
    }

    fn find(&self, a: &Arena, waiting: bool) -> Option<Work> {
        let own = self.own();
        let n = a.queues.len();
        let pop = |q: usize| {
            let slot = &a.queues[q];
            if a.queued() <= 0 || slot.len.load(SeqCst) == 0 {
                return None;
            }
            // https://github.com/milanofthe/rspool/issues/40 (1.4): a thief waits for a held lock.
            let mut queue = lock_ignoring_poison(&slot.entries);
            let e = match q == own {
                true => queue.pop_back(),
                false => queue.pop_front(),
            };
            drop(queue);
            let e = e?;
            slot.len.fetch_sub(1, SeqCst);
            a.add(-1, Part::Queued);
            Some(Work::Entry(e))
        };
        let seats_open = || a.seats_open() && (!waiting || a.blocked() || self.uncovered());
        // https://github.com/milanofthe/rspool/issues/40 (1.4)
        pop(own)
            .or_else(|| (own + 1..n).chain(0..own).find_map(pop))
            .or_else(|| {
                seats_open()
                    .then(|| {
                        (own..n)
                            .chain(0..own)
                            .find_map(|q| self.seat(a, &a.slots[q]))
                    })
                    .flatten()
            })
    }

    unsafe fn run(&self, w: Work, a: &Arena, stop: &dyn Fn() -> bool) {
        match w {
            // SAFETY: the `join` that owns a side returns only once it ran.
            Work::Entry(Entry::Side(job)) => unsafe { job.execute() },
            Work::Entry(Entry::Task(task, origin)) => a.run_task(self, task, origin),
            // SAFETY: a seat of the section is held (see `seat`).
            Work::Help(s) => unsafe { Section::help(s) },
            // SAFETY: a seat of the arena is held (see `seat`).
            Work::Serve(c) => unsafe { self.serve(c, stop) },
        }
    }

    unsafe fn serve(&self, arena: *const Arena, stop: &dyn Fn() -> bool) {
        struct ReturnSeat {
            arena: *const Arena,
            looking: bool,
        }
        impl Drop for ReturnSeat {
            fn drop(&mut self) {
                // SAFETY: the seat is held until this return.
                unsafe { Arena::return_seat(self.arena, self.looking) };
            }
        }
        let mut seat = ReturnSeat {
            arena,
            looking: false,
        };
        {
            // SAFETY: a seat is held; this reference ends before `seat` drops.
            let c = unsafe { &*arena };
            seat.looking = In::within(self, c, || {
                // SAFETY: the `Lent` of the scope's caller outlives the scope (see `Arena`).
                crate::install_shared(unsafe { c.lent.as_ref() }, c.share, || {
                    self.take(c, false, stop)
                })
            });
        }
        drop(seat);
        self.wake_uncovered();
    }

    fn take(&self, a: &Arena, waiting: bool, done: &dyn Fn() -> bool) -> bool {
        let (mut idle, mut looking) = (0u32, false);
        let mut since = (!waiting).then(rsprobe::Instant::now);
        while !done() {
            match self.find(a, waiting) {
                Some(w) => {
                    if looking {
                        a.look(false);
                        looking = false;
                        self.wake_uncovered();
                    }
                    // SAFETY: found in `a`, which this thread waits in or serves.
                    unsafe { self.run(w, a, done) };
                    if !waiting {
                        since = Some(rsprobe::Instant::now());
                    }
                }
                None => {
                    if !looking && !waiting && a.free_seats() > 0 {
                        a.look(true);
                        looking = true;
                    }
                    if let Some(since) = &since {
                        if a.open.load(SeqCst) == 0 || since.elapsed() >= self.spin {
                            break;
                        }
                    }
                    spin_step(&mut idle);
                }
            }
        }
        looking
    }

    fn published(&self) -> (isize, isize) {
        let Count::Pool { queued, seats } = &*self.root.count else {
            unreachable!("the pool's arena counts as a pool")
        };
        (queued.load(SeqCst), seats.load(SeqCst))
    }

    fn uncovered(&self) -> bool {
        let (queued, seats) = self.published();
        queued + seats > self.idle.spinning.load(SeqCst) as isize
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

    fn take_job(&self) -> Option<crate::Job> {
        if self.jobs_queued.load(SeqCst) == 0 {
            return None;
        }
        let mut jobs = lock_ignoring_poison(&self.jobs);
        if jobs.is_empty() || self.jobs_running.load(SeqCst) >= self.jobs_at_once {
            return None;
        }
        self.jobs_running.fetch_add(1, SeqCst);
        self.jobs_queued.fetch_sub(1, SeqCst);
        jobs.pop_front()
    }

    fn job_due(&self) -> bool {
        let running = self.jobs_running.load(SeqCst);
        let queued = self.jobs_queued.load(SeqCst);
        let want = self.jobs_at_once.min(running.saturating_add(queued));
        running + self.idle.spinning.load(SeqCst) < want
    }

    fn run_job(&self, job: crate::Job) {
        struct Finish<'a>(&'a AtomicUsize);
        impl Drop for Finish<'_> {
            fn drop(&mut self) {
                self.0.fetch_sub(1, SeqCst);
            }
        }
        let _finish = Finish(&self.jobs_running);
        let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(job));
    }

    fn wait_until(&self, a: &Arena, done: impl Fn() -> bool) {
        self.take(a, true, &done);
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
            let (queued, seats) = self.published();
            let due = queued > 0 || seats > 0;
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
                self.idle.spinning.fetch_sub(1, SeqCst);
                while let Some(job) = self.take_job() {
                    self.run_job(job);
                }
                return;
            }
            if let Some(w) = self.find(&self.root, false) {
                self.stop_looking();
                // SAFETY: found in the pool's arena.
                unsafe { self.run(w, &self.root, &|| false) };
                self.idle.spinning.fetch_add(1, SeqCst);
                since = rsprobe::Instant::now();
                continue;
            }
            if let Some(job) = self.take_job() {
                self.stop_looking();
                self.run_job(job);
                self.idle.spinning.fetch_add(1, SeqCst);
                self.wake(|| self.job_due());
                since = rsprobe::Instant::now();
                continue;
            }
            if since.elapsed() < self.spin {
                spin_step(&mut idle);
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
        let rejected = {
            let mut guard = lock_ignoring_poison(slot);
            if guard.is_none() {
                *guard = Some(p);
                None
            } else {
                Some(p)
            }
        };
        if let Some(p) = rejected {
            let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| drop(p)));
        }
    }
}

fn resume(slot: Panic) {
    if let Some(p) = slot.into_inner().unwrap_or_else(|e| e.into_inner()) {
        std::panic::resume_unwind(p);
    }
}

#[repr(C)]
struct Section<'a> {
    link: Link,
    f: &'a Piece<'a>,
    n: usize,
    issuer: *const In,
    next: Line<AtomicUsize>,
    seats: Line<AtomicUsize>,
    left: AtomicUsize,
    panic: Panic,
    origin: Origin,
}

impl Section<'_> {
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

    unsafe fn help(section: *const Section<'static>) {
        // SAFETY: a section whose seat this helper holds, so it lives until the increment of `left`, the last touch (see `Shared::seat`).
        let left = unsafe { &(*section).left };
        struct Leave<'a>(&'a AtomicUsize);
        impl Drop for Leave<'_> {
            fn drop(&mut self) {
                self.0.fetch_add(1, SeqCst);
            }
        }
        let _leave = Leave(left);
        let section = unsafe { &*section };
        In::run(section.issuer, || section.origin.run(|| section.take()));
    }
}

struct SideJob<'a> {
    f: Mutex<Option<&'a mut (dyn FnMut() + Send)>>,
    done: AtomicBool,
    panic: Panic,
    origin: Origin,
    issuer: *const In,
}

impl SideJob<'_> {
    fn call_once(&self) {
        if let Some(f) = lock_ignoring_poison(&self.f).take() {
            catch(&self.panic, f);
        }
    }

    unsafe fn run(data: *const ()) {
        let job = data as *const SideJob<'_>;
        // SAFETY: `data` is a `SideJob` that its `join` waits for, so it lives until `done` is set, the last touch.
        let done = unsafe { &(*job).done };
        struct Finish<'a>(&'a AtomicBool);
        impl Drop for Finish<'_> {
            fn drop(&mut self) {
                self.0.store(true, SeqCst);
            }
        }
        let _finish = Finish(done);
        let job = unsafe { &*job };
        In::run(job.issuer, || job.origin.run(|| job.call_once()));
    }
}

impl Workers {
    /// A pool of `threads` threads (the caller one of them, at most 65535),
    /// waiting [`SPIN`] for work before they sleep.
    ///
    /// # Errors
    /// The error of [`std::thread::Builder::spawn`] if a worker thread cannot
    /// be started. The workers started before it are shut down and joined.
    pub fn new(threads: usize) -> std::io::Result<Self> {
        Self::with_spin(threads, SPIN)
    }

    /// [`new`](Self::new) with the workers waiting `spin` for work, and a
    /// thread keeping its seat of a scope that long without work.
    ///
    /// # Errors
    /// As [`new`](Self::new).
    pub fn with_spin(threads: usize, spin: std::time::Duration) -> std::io::Result<Self> {
        let threads = threads.clamp(1, MOST_THREADS);
        let root = Arena::new(
            threads,
            Count::Pool {
                queued: AtomicIsize::new(0),
                seats: AtomicIsize::new(0),
            },
            std::ptr::null(),
            threads as u64 - 1,
            std::ptr::null(),
            crate::WHOLE_POOL,
            std::ptr::null(),
        );
        let shared = Arc::new(Shared {
            root,
            idle: Line(Idle {
                spinning: Line(AtomicUsize::new(0)),
                sleepers: AtomicUsize::new(0),
                woken: Mutex::new(0),
                wake: Condvar::new(),
            }),
            shutdown: Line(AtomicBool::new(false)),
            spin,
            jobs: Mutex::new(VecDeque::new()),
            jobs_queued: Line(AtomicUsize::new(0)),
            jobs_running: Line(AtomicUsize::new(0)),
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
        let width = width.min(crate::share(self.threads));
        if width < 2 || n < 2 {
            (0..n).for_each(f);
            return;
        }
        let sh = &*self.shared;
        let a = sh.here();
        let helpers = (n - 1).min(width - 1);
        let section = Section {
            link: Link::new(Kind::Section),
            f,
            n,
            issuer: In::here(),
            next: Line(AtomicUsize::new(0)),
            seats: Line(AtomicUsize::new(helpers)),
            left: AtomicUsize::new(0),
            panic: Mutex::new(None),
            origin: Origin::here(),
        };
        let slot = sh.publish(a, Link::of(&section), helpers);
        struct CloseSection<'a> {
            sh: &'a Shared,
            a: &'a Arena,
            slot: &'a Slot,
            section: &'a Section<'a>,
            helpers: usize,
            closed: bool,
        }
        impl CloseSection<'_> {
            fn close_and_wait(&mut self) {
                if self.closed {
                    return;
                }
                self.closed = true;
                let taken = self.sh.close(self.a, self.slot, self.section, self.helpers);
                self.sh.wait_until(self.a, || {
                    self.slot.readers.load(SeqCst) == 0 && self.section.left.load(SeqCst) == taken
                });
            }
        }
        impl Drop for CloseSection<'_> {
            fn drop(&mut self) {
                self.close_and_wait();
            }
        }
        let mut close = CloseSection {
            sh,
            a,
            slot,
            section: &section,
            helpers,
            closed: false,
        };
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
        close.close_and_wait();
        drop(close);
        if let Some(t) = wait_start_if_recorded {
            rsprobe::time!(DEBUG, "wait", t.elapsed().as_nanos());
        }
        resume(section.panic);
    }

    fn join(&self, a: &mut (dyn FnMut() + Send), b: &mut (dyn FnMut() + Send)) {
        if crate::share(self.threads) < 2 {
            a();
            b();
            return;
        }
        let sh = &*self.shared;
        let arena = sh.here();
        let side = SideJob {
            f: Mutex::new(Some(b)),
            done: AtomicBool::new(false),
            panic: Mutex::new(None),
            origin: Origin::here(),
            issuer: In::here(),
        };
        let job = Job {
            data: &side as *const SideJob<'_> as *const (),
            run: SideJob::run,
        };
        sh.push(arena, Entry::Side(job));
        struct WaitSide<'a> {
            sh: &'a Shared,
            arena: &'a Arena,
            side_done: &'a AtomicBool,
            job: Job,
            done: bool,
        }
        impl Drop for WaitSide<'_> {
            fn drop(&mut self) {
                if !self.done && !self.sh.retract(self.arena, self.job) {
                    self.sh
                        .wait_until(self.arena, || self.side_done.load(SeqCst));
                }
            }
        }
        let mut wait = WaitSide {
            sh,
            arena,
            side_done: &side.done,
            job,
            done: false,
        };
        let first: Panic = Mutex::new(None);
        catch(&first, a);
        wait.done = true;
        if sh.retract(arena, job) {
            side.call_once();
        } else {
            sh.wait_until(arena, || side.done.load(SeqCst));
        }
        drop(wait);
        resume(first);
        resume(side.panic);
    }

    fn scope<'s>(&self, width: usize, body: &mut (dyn FnMut(&dyn Spawn<'s>) + Send)) {
        let width = width.min(crate::share(self.threads));
        if width < 2 {
            return crate::pool::queued(|s| body(s));
        }
        let sh = &*self.shared;
        let parent = sh.here();
        let seats = width as u64 - 1;
        let arena = Arena::new(
            self.threads,
            Count::Scope {
                seats: AtomicIsize::new(0),
                state: AtomicU64::new(seats * FREE + BIAS),
            },
            parent,
            seats,
            crate::lent_here(),
            width,
            In::here(),
        );
        let slot = sh.publish(parent, Link::of(&arena), 0);
        arena.open.store(1, SeqCst);
        struct CloseArena<'a> {
            sh: &'a Shared,
            arena: &'a Arena,
            slot: &'a Slot,
            seats: u64,
            body_open: bool,
        }
        impl Drop for CloseArena<'_> {
            fn drop(&mut self) {
                if self.body_open {
                    self.arena.open.fetch_sub(1, SeqCst);
                }
                self.sh
                    .wait_until(self.arena, || self.arena.open.load(SeqCst) == 0);
                self.sh.unlink(self.slot, Link::of(self.arena));
                self.sh.wait_until(self.arena, || {
                    self.slot.readers.load(SeqCst) == 0 && self.arena.free_seats() == self.seats
                });
            }
        }
        let mut close = CloseArena {
            sh,
            arena: &arena,
            slot,
            seats,
            body_open: true,
        };
        In::within(sh, &arena, || {
            let tasks = Tasks { sh, a: &arena };
            let spawn: &dyn Spawn<'static> = &tasks;
            // SAFETY: the tasks borrow nothing that outlives the scope beyond `'s`, and the scope returns only once every task ran.
            let spawn: &dyn Spawn<'s> =
                unsafe { std::mem::transmute::<&dyn Spawn<'static>, &dyn Spawn<'s>>(spawn) };
            crate::piece(None, width, || {
                catch(&arena.panic, || body(spawn));
                close.body_open = false;
                arena.open.fetch_sub(1, SeqCst);
                sh.wait_until(&arena, || arena.open.load(SeqCst) == 0);
            });
        });
        drop(close);
        resume(arena.panic);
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
    fn a_thread_takes_a_seat_of_a_scope_only_where_one_is_offered() {
        let root = Arena::new(
            1,
            Count::Pool {
                queued: AtomicIsize::new(0),
                seats: AtomicIsize::new(0),
            },
            std::ptr::null(),
            0,
            std::ptr::null(),
            crate::WHOLE_POOL,
            std::ptr::null(),
        );
        let scope = |free: u64, looking: u64, pending: u64| {
            let state = free * FREE + looking * LOOK + BIAS + pending;
            let count = Count::Scope {
                seats: AtomicIsize::new(0),
                state: AtomicU64::new(state),
            };
            Arena::new(1, count, &root, free, std::ptr::null(), 2, std::ptr::null())
        };
        assert!(!scope(1, 0, 0).take_seat(), "no work pending");
        assert!(!scope(0, 0, 1).take_seat(), "no seat free");
        assert!(
            !scope(1, 1, 1).take_seat(),
            "the work covered by a looking thread"
        );
        assert!(
            scope(1, 1, 2).take_seat(),
            "work beyond the looking threads"
        );
    }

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
                                w.scope(2 + (r + i) % 2, &mut |s: &dyn Spawn<'_>| {
                                    s.spawn(Box::new(move |s: &dyn Spawn<'_>| {
                                        w.run_width(3, 2, &|_| ());
                                        w.join(&mut || {}, &mut || {});
                                        w.scope(2, &mut |s: &dyn Spawn<'_>| {
                                            s.spawn(Box::new(|_: &dyn Spawn<'_>| ()));
                                        });
                                        s.spawn(Box::new(move |_: &dyn Spawn<'_>| {
                                            maybe_panic((c + i) % 3 == 0)
                                        }));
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
        let Count::Pool { queued, seats } = &*sh.root.count else {
            unreachable!()
        };
        assert_eq!(seats.load(SeqCst), 0, "open seats");
        for slot in sh.root.slots.iter() {
            assert!(slot.newest.load(SeqCst).is_null(), "a section linked");
            assert_eq!(slot.readers.load(SeqCst), 0, "readers");
        }
        assert_eq!(queued.load(SeqCst), 0, "queued");
        assert!(sh
            .root
            .queues
            .iter()
            .all(|q| q.len.load(SeqCst) == 0 && lock_ignoring_poison(&q.entries).is_empty()));
        assert_eq!(sh.idle.spinning.load(SeqCst), 0, "spinning");
        assert_eq!(*lock_ignoring_poison(&sh.idle.woken), 0, "woken");
        assert_eq!(sh.jobs_queued.load(SeqCst), 0, "jobs queued");
        assert_eq!(sh.jobs_running.load(SeqCst), 0, "jobs running");
    }

    #[test]
    fn panicking_drop_of_a_second_panic_payload_is_contained() {
        struct Bomb;
        impl Drop for Bomb {
            fn drop(&mut self) {
                panic!("drop of rejected payload");
            }
        }
        let w = Workers::with_spin(3, std::time::Duration::ZERO).unwrap();
        let res = catch_unwind(AssertUnwindSafe(|| {
            w.run_width(6, 3, &|_| std::panic::panic_any(Bomb));
        }));
        assert!(res.is_err());
        let _ = catch_unwind(AssertUnwindSafe(|| drop(res)));
        let res = catch_unwind(AssertUnwindSafe(|| {
            w.scope(3, &mut |s: &dyn Spawn<'_>| {
                for _ in 0..4 {
                    s.spawn(Box::new(|_: &dyn Spawn<'_>| std::panic::panic_any(Bomb)));
                }
            });
        }));
        assert!(res.is_err());
        let _ = catch_unwind(AssertUnwindSafe(|| drop(res)));
        let sum = AtomicUsize::new(0);
        w.run_width(8, 3, &|i| {
            sum.fetch_add(i, SeqCst);
        });
        assert_eq!(sum.load(SeqCst), 28);
    }
}
