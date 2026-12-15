//! A library's own parallel structure: two sides of a `join`,
//! the tasks of a `scope`, a section entered whole. On the pool lent to the
//! calling thread where the work is worth a second thread, else one after
//! the other on the calling thread.

use crate::pool::queued;
use crate::{install_shared, own_share, piece, share, with_lent, Origin, Spawn, Work};

/// `(a(), b())`: side by side on the lent pool where two pieces of `work`
/// are worth it there, each side a piece with half of this thread's share;
/// else `a` and then `b` here. A panic of either reaches the caller.
pub fn join<A: Send, B: Send>(
    work: Work<'_>,
    a: impl FnOnce() -> A + Send,
    b: impl FnOnce() -> B + Send,
) -> (A, B) {
    with_lent(|lent| match lent {
        Some(l) if work.width(2) >= 2 => {
            let half = (share(l.pool.threads()) / 2).max(1);
            l.join(|| piece(Some(l), half, a), || piece(Some(l), half, b))
        }
        _ => (a(), b()),
    })
}

/// `body(spawn)` and every task started through `spawn`: on the lent pool
/// on as many threads of this thread's share as `work` is worth there,
/// where that is two or more; else here, the tasks one after the other
/// after `body`. The body, the tasks and everything they open run on those
/// threads together, and each of them with that many as its share.
pub fn scope<'s, R: Send>(work: Work<'_>, body: impl FnOnce(&dyn Spawn<'s>) -> R + Send) -> R {
    with_lent(|lent| match lent {
        Some(l) => match work.width(usize::MAX) {
            k if k >= 2 => l.scope(k, body),
            _ => queued(body),
        },
        None => queued(body),
    })
}

/// `f()` on the lent pool, as one of its threads, where `work` is worth
/// more than one of them, with the pool and this thread's share of it lent
/// inside; else here.
pub fn enter<R: Send>(work: Work<'_>, f: impl FnOnce() -> R + Send) -> R {
    with_lent(|lent| match lent {
        Some(l) if work.width(usize::MAX) >= 2 => {
            let (origin, share) = (Origin::here(), own_share());
            l.enter(|| install_shared(Some(l), share, || origin.run(f)))
        }
        _ => f(),
    })
}
