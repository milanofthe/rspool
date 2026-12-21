//! One set of worker threads several libraries share, and sections that go
//! as wide as their work is worth on them.
//!
//! A host lends a [`Pool`] ([`install`]); every section the code it calls
//! opens runs on it, whatever library that code is in: a model's
//! evaluations, a sparse factorization between them, a frequency sweep.
//! One set of threads, kept awake across the short serial stretches between
//! sections ([`Workers`]), instead of pools competing for the cores.
//!
//! A section runs on as many threads as its work is worth, one included:
//! its work in ns as the caller estimates it (a count of ops at a [`Rate`],
//! or ns, a [`Work`]) against what a section costs the pool on `k` threads
//! (its [`Dispatch`], which [`Workers`] measure when they start). A section
//! not worth a second thread runs on the calling thread without touching
//! the pool, so small work stays serial and large work goes wide on any
//! machine, with no threshold tuned to one.
//!
//! A loop over `n` items ([`ranges_init`], and on it [`ranges`],
//! [`chunks_mut`], [`map_init`], [`map`], [`map_owned`]) is such a section
//! whose threads claim ranges of the items until none is left, each with a
//! state of its own: the width and the length of the ranges both follow
//! from the caller's estimate of the work ([`Dispatch::ranges`]). A section
//! that writes several slices by range takes them as [`Disjoint`].
//!
//! A section on `k` threads leaves the sections its pieces open the pool's
//! threads over `k` ([`Work::width`]): inside a section as wide as the pool,
//! everything runs serially on its piece's thread; inside a narrower one,
//! the idle threads go to the pieces' own sections.
//!
//! The threads that a piece has, its share, bound its work: no work of a
//! piece runs on more threads at once than its share, counting its own
//! thread, the pieces of its sections, the sides of its joins, the tasks of
//! its scopes, everything those open in turn, and the threads that wait
//! inside any of them; also where other threads of the pool are idle. The
//! pieces of a section and the sides of a join divide the share; the tasks
//! of a scope, whose number is open, run on the seats of the scope's arena
//! ([`Workers`]), which bound them and everything they open together. A
//! host that wants more threads used lends a larger share.
//!
//! Every result is the same however a section runs: no piece's arithmetic
//! may depend on how its pieces are scheduled or how many threads run them.
//!
//! A process whose calls each lend one pool (the bindings of a library for
//! an interpreter) holds it with [`hold`] and lends [`held`].
//!
//! Where nothing is lent, every section runs serially on the calling thread.
//!
//! Work that runs on another thread than the one that issued it (the pieces
//! a helper of a section claims, a side of a `join` or a task of a `scope`
//! that another thread takes from a queue) runs with the issuing thread's
//! current [`rsprobe`] node entered, so its scopes and counts land under
//! that node and its time in the node's `busy`. Every section counts at the
//! current node, at level DEBUG: `sections`, `width` (the threads it ran on,
//! one for a serial one) and `serial`. A wide section on [`Workers`] adds `wait`, the time the
//! calling thread waits for its helpers after its own pieces.

use std::cell::Cell;
use std::sync::Arc;

mod admission;
pub mod background;
pub mod constants;
mod dispatch;
mod held;
mod here;
mod memory;
mod pool;
mod process;
mod ranges;
mod rate;
mod workers;

pub use admission::{MemoryGate, MemoryPermit, MemoryWait};
pub use dispatch::Dispatch;
pub use held::{held, hold};
pub use here::{enter, join, scope};
pub use memory::{MemoryBudget, MemoryUsage, Reservation};
use pool::Once;
pub use pool::{Job, Piece, Pool, Serial, Spawn, Task};
pub use process::{available_memory, resident_memory};
pub use ranges::{chunks_mut, map, map_init, map_owned, ranges, ranges_init, Disjoint};
pub use rate::{Rate, Work};
pub use workers::Workers;

#[cfg_attr(any(target_arch = "x86_64", target_arch = "aarch64"), repr(align(128)))]
#[cfg_attr(
    not(any(target_arch = "x86_64", target_arch = "aarch64")),
    repr(align(64))
)]
pub(crate) struct Line<T>(pub(crate) T);

impl<T> std::ops::Deref for Line<T> {
    type Target = T;
    fn deref(&self) -> &T {
        &self.0
    }
}

const _: () = assert!(std::mem::align_of::<Line<u8>>() == constants::CACHE_LINE);

pub(crate) fn lock_ignoring_poison<T>(m: &std::sync::Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

/// A pool lent to the code a host calls, and what a section costs on it.
#[derive(Clone)]
pub struct Lent {
    pub pool: Arc<dyn Pool>,
    /// The pool's [`Pool::dispatch`], or another for a host that wants every
    /// section wide ([`Dispatch::free`]) or none ([`Dispatch::never`]).
    pub dispatch: Dispatch,
}

impl Lent {
    /// `pool` with what a section costs on it.
    pub fn new(pool: Arc<dyn Pool>) -> Self {
        let dispatch = pool.dispatch();
        Lent { pool, dispatch }
    }

    /// `f()`, run by the pool's [`Pool::enter`]; if the pool did not run it,
    /// on the calling thread after. A panic of `f` reaches the caller.
    pub fn enter<R: Send>(&self, f: impl FnOnce() -> R + Send) -> R {
        let mut f = Once::Ready(f);
        self.pool.enter(&mut || f.run(|f| f()));
        f.finish(|f| f())
    }

    /// `(a(), b())`, run by the pool's [`Pool::join`]; a side the pool did
    /// not run runs on the calling thread after. A panic of either reaches
    /// the caller once both are done, `a`'s first.
    pub fn join<A: Send, B: Send>(
        &self,
        a: impl FnOnce() -> A + Send,
        b: impl FnOnce() -> B + Send,
    ) -> (A, B) {
        let (mut a, mut b) = (Once::Ready(a), Once::Ready(b));
        self.pool
            .join(&mut || a.run(|f| f()), &mut || b.run(|f| f()));
        a.run(|f| f());
        b.run(|f| f());
        (a.finish(|f| f()), b.finish(|f| f()))
    }

    /// `body(spawn)`, run by the pool's [`Pool::scope`] on at most `width`
    /// threads, returning once it and every task it started ran; if the
    /// pool did not run `body`, on the calling thread after, its tasks one
    /// after the other after it. A panic of `body` reaches the caller; one
    /// of a task, as the pool passes it on.
    pub fn scope<'s, R: Send>(
        &self,
        width: usize,
        body: impl FnOnce(&dyn Spawn<'s>) -> R + Send,
    ) -> R {
        let mut body = Once::Ready(body);
        self.pool
            .scope(width, &mut |s: &dyn Spawn<'s>| body.run(|f| f(s)));
        body.finish(pool::queued)
    }
}

thread_local! {
    static CURRENT: Cell<*const Lent> = const { Cell::new(std::ptr::null()) };
    static SHARE: Cell<usize> = const { Cell::new(WHOLE_POOL) };
}

pub(crate) const WHOLE_POOL: usize = 0;

#[derive(Clone, Copy)]
pub(crate) struct Origin(rsprobe::Handle);

impl Origin {
    pub(crate) fn here() -> Origin {
        Origin(rsprobe::current())
    }

    pub(crate) fn run<R>(self, f: impl FnOnce() -> R) -> R {
        let _node = self.0.enter();
        f()
    }
}

pub(crate) fn section(n: usize, k: usize, f: &Piece<'_>, wide: impl FnOnce()) {
    if k < 2 {
        (0..n).for_each(f);
    } else {
        wide();
    }
    counted(k);
}

pub(crate) fn counted(k: usize) {
    rsprobe::add!(DEBUG, "sections", 1);
    rsprobe::add!(DEBUG, "width", k);
    if k < 2 {
        rsprobe::add!(DEBUG, "serial", 1);
    }
}

/// Run `f` with `pool` lent: the sections `f` opens run on it, as wide as
/// its [`Pool::dispatch`] makes them worth. The previous one comes back when
/// `f` returns (or unwinds).
///
/// Inside work that has a share of a pool (a piece of a section, a side of
/// a `join`, a task of a scope), `f` keeps that share: `install` changes
/// which pool and which section cost are lent, never how many threads the
/// work may use, and work that `f` opens on the pool that the share is of
/// stays inside the scope it runs in.
pub fn install<R>(pool: Arc<dyn Pool>, f: impl FnOnce() -> R) -> R {
    install_lent(Lent::new(pool), f)
}

/// [`install`] with the section cost given.
pub fn install_lent<R>(lent: Lent, f: impl FnOnce() -> R) -> R {
    install_shared(Some(&lent), own_share(), f)
}

pub(crate) fn install_shared<R>(lent: Option<&Lent>, share: usize, f: impl FnOnce() -> R) -> R {
    struct Restore(*const Lent, usize);
    impl Drop for Restore {
        fn drop(&mut self) {
            CURRENT.with(|c| c.set(self.0));
            SHARE.with(|s| s.set(self.1));
        }
    }
    let _restore = Restore(
        CURRENT.with(|c| c.replace(lent.map_or(std::ptr::null(), std::ptr::from_ref))),
        SHARE.with(|s| s.replace(share)),
    );
    f()
}

pub(crate) fn with_lent<R>(f: impl FnOnce(Option<&Lent>) -> R) -> R {
    let lent = CURRENT.with(Cell::get);
    // SAFETY: `CURRENT` is null or the `Lent` of the innermost `install_shared` on this thread, borrowed for that call, which puts the previous one back when it returns or unwinds; `f` runs inside the call, and the reference does not outlive `f`.
    f(unsafe { lent.as_ref() })
}

/// What is lent on this thread.
pub fn current() -> Option<Lent> {
    with_lent(|l| l.cloned())
}

/// Whether a pool is lent on this thread (nothing taken or cloned).
pub fn is_lent() -> bool {
    !CURRENT.with(Cell::get).is_null()
}

pub(crate) fn lent_here() -> *const Lent {
    CURRENT.with(Cell::get)
}

pub(crate) fn share(threads: usize) -> usize {
    match SHARE.with(|s| s.get()) {
        WHOLE_POOL => threads,
        s => s.min(threads),
    }
}

pub(crate) fn own_share() -> usize {
    SHARE.with(|s| s.get())
}

pub(crate) fn piece<R>(lent: Option<&Lent>, inner: usize, f: impl FnOnce() -> R) -> R {
    with_lent(|here| install_shared(lent.or(here), inner, f))
}

pub(crate) fn with_dispatch<R>(f: impl FnOnce(&Dispatch) -> R) -> R {
    with_lent(|l| f(l.map_or(Dispatch::never_ref(), |l| &l.dispatch)))
}

pub(crate) fn width(work: f64, pieces: usize) -> usize {
    if pieces < 2 || !(work > 0.0) {
        return 1;
    }
    with_lent(|l| {
        l.map_or(1, |l| {
            let cap = share(l.pool.threads());
            l.dispatch.width_up_to(work, pieces, cap)
        })
    })
}

/// `f(i)` for `i` in `0..n` on `k` threads of the lent pool (the calling
/// one among them), within this thread's share of an enclosing section;
/// serially for `k < 2` or where nothing is lent.
pub fn run_width(n: usize, k: usize, f: &Piece<'_>) {
    with_lent(|lent| match lent {
        Some(l) if n >= 2 && k >= 2 => {
            let cap = share(l.pool.threads());
            let k = k.min(n).min(cap).max(1);
            let inner = (cap / k).max(1);
            section(n, k, f, || {
                l.pool.run_width(n, k, &|i| piece(Some(l), inner, || f(i)))
            });
        }
        _ => section(n, 1, f, || ()),
    })
}

/// Run a section with at most `limit` threads from the current share.
/// A limit of zero runs the section on the caller alone. The enclosing
/// share is restored on return or panic.
pub fn with_threads<R>(limit: usize, f: impl FnOnce() -> R) -> R {
    let limit = limit.max(1);
    let next = match own_share() {
        WHOLE_POOL => limit,
        s => s.min(limit),
    };
    with_lent(|lent| install_shared(lent, next, f))
}

/// The threads of the lent pool this thread may use: all of them, or in a
/// piece of a section its share of them; one where none is lent. What a
/// library sizes its own work by: a piece of a sweep whose every thread
/// takes points has one, as if it ran alone.
pub fn threads() -> usize {
    with_lent(|l| l.map_or(1, |l| share(l.pool.threads())).max(1))
}

/// What a section costs on the lent pool ([`Dispatch::never`] where none
/// is).
pub fn dispatch() -> Dispatch {
    with_dispatch(Dispatch::clone)
}
