//! A library's own parallel structure at [`Here`]: two sides of a `join`,
//! the tasks of a `scope`, a section entered whole. On the pool lent to the
//! calling thread where the work is worth a second thread, else one after
//! the other on the calling thread.

use crate::pool::{queued, Task};
use crate::{
    as_piece, current, install_lent, share_of, width, Go, Here, Lent, Origin, Spawn, Work,
};

/// `(a(), b())`: side by side on the lent pool where two pieces of `work`
/// are worth it there, each side a piece with half of this thread's share;
/// else `a` and then `b` here. A panic of either reaches the caller.
pub fn join<A: Send, B: Send>(
    work: Work<'_>,
    a: impl FnOnce() -> A + Send,
    b: impl FnOnce() -> B + Send,
) -> (A, B) {
    match (work.go::<Here>(2), current()) {
        (Go::Here, _) | (_, None) => (a(), b()),
        (_, Some(l)) => {
            let half = Some((share_of(l.pool.threads()) / 2).max(1));
            l.join(
                || as_piece(Some(&l), half, a),
                || as_piece(Some(&l), half, b),
            )
        }
    }
}

/// `body(spawn)` and every task started through `spawn`: on the lent pool
/// where `work` is worth a second thread there, each task a piece; else
/// here, the tasks one after the other after `body`.
pub fn scope<'s, R: Send>(work: Work<'_>, body: impl FnOnce(&dyn Spawn<'s>) -> R + Send) -> R {
    match current() {
        Some(l) if work.go::<Here>(usize::MAX) != Go::Here => l.scope(|sp| {
            body(&Pieces {
                spawn: sp,
                lent: &l,
            })
        }),
        _ => queued(body),
    }
}

/// `f()` on the lent pool, as one of its threads, where `work` ns are worth
/// more than one of them, with the pool lent inside; else here.
pub fn enter<R: Send>(work: f64, f: impl FnOnce() -> R + Send) -> R {
    match current() {
        Some(l) if width(work, usize::MAX) > 1 => {
            let origin = Origin::here();
            l.enter(|| install_lent(l.clone(), || origin.run(f)))
        }
        _ => f(),
    }
}

struct Pieces<'a, 's> {
    spawn: &'a dyn Spawn<'s>,
    lent: &'a Lent,
}

impl<'s> Spawn<'s> for Pieces<'_, 's> {
    fn spawn(&self, task: Task<'s>) {
        let lent = self.lent.clone();
        self.spawn.spawn(Box::new(move |sp: &dyn Spawn<'s>| {
            as_piece(Some(&lent), None, || {
                task(&Pieces {
                    spawn: sp,
                    lent: &lent,
                })
            })
        }));
    }
}
