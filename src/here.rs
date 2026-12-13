//! A library's own parallel structure: two sides of a `join`,
//! the tasks of a `scope`, a section entered whole. On the pool lent to the
//! calling thread where the work is worth a second thread, else one after
//! the other on the calling thread.

use crate::pool::{queued, Task};
use crate::{current, install_shared, own_share, piece, share, Lent, Origin, Spawn, Work};

/// `(a(), b())`: side by side on the lent pool where two pieces of `work`
/// are worth it there, each side a piece with half of this thread's share;
/// else `a` and then `b` here. A panic of either reaches the caller.
pub fn join<A: Send, B: Send>(
    work: Work<'_>,
    a: impl FnOnce() -> A + Send,
    b: impl FnOnce() -> B + Send,
) -> (A, B) {
    match current() {
        Some(l) if work.width(2) >= 2 => {
            let half = (share(l.pool.threads()) / 2).max(1);
            l.join(|| piece(Some(&l), half, a), || piece(Some(&l), half, b))
        }
        _ => (a(), b()),
    }
}

/// `body(spawn)` and every task started through `spawn`: on the lent pool
/// where `work` is worth a second thread there, each task a piece; else
/// here, the tasks one after the other after `body`. A task has the share
/// of the thread that started it, whichever thread runs it.
pub fn scope<'s, R: Send>(work: Work<'_>, body: impl FnOnce(&dyn Spawn<'s>) -> R + Send) -> R {
    match current() {
        Some(l) if work.width(usize::MAX) >= 2 => l.scope(|sp| {
            body(&Pieces {
                spawn: sp,
                lent: &l,
            })
        }),
        _ => queued(body),
    }
}

/// `f()` on the lent pool, as one of its threads, where `work` is worth
/// more than one of them, with the pool and this thread's share of it lent
/// inside; else here.
pub fn enter<R: Send>(work: Work<'_>, f: impl FnOnce() -> R + Send) -> R {
    match current() {
        Some(l) if work.width(usize::MAX) >= 2 => {
            let (origin, share) = (Origin::here(), own_share());
            l.enter(|| install_shared(l.clone(), share, || origin.run(f)))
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
        let (lent, share) = (self.lent.clone(), own_share());
        self.spawn.spawn(Box::new(move |sp: &dyn Spawn<'s>| {
            piece(Some(&lent), share, || {
                task(&Pieces {
                    spawn: sp,
                    lent: &lent,
                })
            })
        }));
    }
}
