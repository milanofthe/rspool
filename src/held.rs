//! One pool for a process whose calls each lend it around their work, the
//! bindings of a library for an interpreter, say. Every library in the
//! process that lends it shares its threads.

use std::sync::{Arc, Mutex};

use crate::{lock_ignoring_poison, Pool, Serial, Workers};

static HELD: Mutex<Option<Arc<dyn Pool>>> = Mutex::new(None);

fn build(threads: usize) -> std::io::Result<Arc<dyn Pool>> {
    let n = match threads {
        0 => std::thread::available_parallelism().map_or(1, |p| p.get()),
        n => n,
    };
    Ok(match n {
        1 => Arc::new(Serial),
        n => Arc::new(Workers::new(n)?),
    })
}

/// Hold a pool of `threads` workers for every later [`held`], `0` for one
/// per logical core. A section running on the pool held before keeps it
/// until it ends.
pub fn hold(threads: usize) -> std::io::Result<()> {
    let pool = build(threads)?;
    // A worker finishing a job on the old pool may call held().
    let old = lock_ignoring_poison(&HELD).replace(pool);
    drop(old);
    Ok(())
}

/// The pool held, after holding one of `threads` workers if none is.
pub fn held(threads: usize) -> std::io::Result<Arc<dyn Pool>> {
    let mut held = lock_ignoring_poison(&HELD);
    let pool = match held.as_ref() {
        Some(pool) => Arc::clone(pool),
        None => build(threads)?,
    };
    *held = Some(Arc::clone(&pool));
    Ok(pool)
}
