//! A section's work as its caller estimates it, and how wide that makes it
//! run.

use crate::Piece;

/// What an op of some kind of work costs, in ns: the caller's constant
/// estimate. Nothing is measured or learned at run time; a section's work is
/// its ops at this cost ([`Work::of`]).
#[derive(Debug)]
pub struct Rate {
    ns: f32,
}

impl Rate {
    /// `ns` ns per op.
    pub const fn new(ns: f32) -> Self {
        Rate { ns }
    }

    /// ns per op.
    pub fn ns_per_op(&self) -> f64 {
        self.ns as f64
    }
}

/// A section's work: `ops` at a [`Rate`] ([`of`](Self::of)), or an estimate
/// in ns ([`ns`](Self::ns)).
#[derive(Clone, Copy, Debug)]
pub struct Work<'r> {
    ops: f64,
    rate: Option<&'r Rate>,
}

impl<'r> Work<'r> {
    /// `ns` ns of work.
    pub fn ns(ns: f64) -> Self {
        Work {
            ops: ns,
            rate: None,
        }
    }

    /// `ops` ops at `rate`.
    pub fn of(ops: f64, rate: &'r Rate) -> Self {
        Work {
            ops,
            rate: Some(rate),
        }
    }

    /// The work in ns.
    pub fn time(&self) -> f64 {
        match self.rate {
            Some(r) => self.ops * r.ns_per_op(),
            None => self.ops,
        }
    }

    /// The threads the section runs on in `pieces` pieces: as many of the
    /// lent pool's as its work is worth against what a section costs there
    /// ([`Dispatch::width`](crate::Dispatch::width)), within this thread's
    /// share of an enclosing section; one (serially) where nothing is lent.
    pub fn width(&self, pieces: usize) -> usize {
        crate::width(self.time(), pieces)
    }

    /// The section, `n` pieces of this work: serially or on as many threads
    /// as it is worth.
    pub fn run(&self, n: usize, f: &Piece<'_>) {
        crate::run_width(n, self.width(n), f)
    }
}
