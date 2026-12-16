use crate::lock_ignoring_poison;
use std::sync::{Arc, Mutex};

/// A byte budget shared by the callers holding its clones. The caller chooses
/// which data is mandatory and how much optional work fits in the rest.
/// This counts reservations, independently of the allocator and resident set.
#[derive(Clone, Debug)]
pub struct MemoryBudget(Arc<Mutex<MemoryUsage>>);

/// One snapshot of the budget and all outstanding reservations.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MemoryUsage {
    /// Bytes held by all owners together.
    pub used: usize,
    /// Limit for admitting optional bytes.
    pub budget: usize,
}

impl MemoryBudget {
    /// A shared budget with no reservations.
    pub fn new(budget: usize) -> Self {
        Self(Arc::new(Mutex::new(MemoryUsage { used: 0, budget })))
    }

    /// Change the limit for future reservations. Existing owners keep their bytes.
    pub fn set_limit(&self, bytes: usize) {
        lock_ignoring_poison(&self.0).budget = bytes;
    }

    /// Read the limit and outstanding bytes together.
    pub fn usage(&self) -> MemoryUsage {
        *lock_ignoring_poison(&self.0)
    }

    /// Charge all `required` bytes and up to `optional` more in one operation.
    /// Required storage may exceed the limit. To stay within the limit, pass
    /// zero for `required` and check [`Reservation::bytes`] before allocating.
    /// The caller can release a partial grant immediately by dropping it.
    ///
    /// # Panics
    ///
    /// Panics if the total required storage overflows `usize`.
    #[must_use]
    pub fn reserve(&self, required: usize, optional: usize) -> Reservation {
        let mut usage = lock_ignoring_poison(&self.0);
        let used = usage
            .used
            .checked_add(required)
            .expect("reserved bytes overflow");
        let extra = optional.min(usage.budget.saturating_sub(used));
        usage.used = used + extra;
        let held = Reservation {
            budget: self.clone(),
            bytes: required + extra,
        };
        let total = usage.used;
        drop(usage);
        rsprobe::max!(DEBUG, "reserved_bytes", total);
        held
    }
}

/// A single owner's share of a [`MemoryBudget`]. Moving it transfers the
/// charge. Dropping it returns the remaining bytes, including during unwinding.
#[derive(Debug)]
pub struct Reservation {
    budget: MemoryBudget,
    bytes: usize,
}

impl Reservation {
    /// Budget from which this owner can request more space.
    pub fn budget(&self) -> &MemoryBudget {
        &self.budget
    }

    /// Bytes still held by this owner.
    pub fn bytes(&self) -> usize {
        self.bytes
    }

    /// Return the bytes beyond `keep` to the budget.
    pub fn shrink_to(&mut self, keep: usize) {
        if keep < self.bytes {
            lock_ignoring_poison(&self.budget.0).used -= self.bytes - keep;
            self.bytes = keep;
        }
    }

    /// Take ownership of another reservation without releasing its bytes.
    ///
    /// # Panics
    ///
    /// Panics if the two reservations belong to different budgets.
    pub fn absorb(&mut self, mut other: Self) {
        assert!(
            Arc::ptr_eq(&self.budget.0, &other.budget.0),
            "different memory budgets"
        );
        self.bytes += other.bytes;
        other.bytes = 0;
    }
}

impl Drop for Reservation {
    fn drop(&mut self) {
        self.shrink_to(0);
    }
}
