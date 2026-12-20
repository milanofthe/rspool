use crate::lock_ignoring_poison;
use std::sync::{Condvar, Mutex};

/// Admission for jobs that share a resident set. A job supplies its expected
/// additional bytes and its limit on the whole process. Concurrent jobs observe
/// the lowest of their limits. An unknown limit allows only one job.
///
/// The first job may run alone even if its estimate exceeds its limit. The
/// caller must check that its minimum working set fits. Estimates do not
/// enforce a hard limit on allocations.
#[derive(Default)]
pub struct MemoryGate {
    live: Mutex<Live>,
    changed: Condvar,
}

#[derive(Default)]
struct Live {
    outside: u64,
    jobs: Vec<(u64, Option<u64>)>,
    generation: u64,
}

/// The bytes assigned to a job until this permit is dropped.
pub struct MemoryPermit<'a> {
    gate: &'a MemoryGate,
    claim: (u64, Option<u64>),
    /// Resident bytes sampled at admission.
    pub resident: u64,
    /// Resident bytes attributed to work outside the admitted jobs.
    pub outside: u64,
    /// Number of jobs, including this one, at admission.
    pub running: usize,
    /// Number of additional jobs of this size that fit, including this one.
    pub slots: usize,
}

/// A failed attempt. A release before the call to [`Self::wait`] also wakes it.
pub struct MemoryWait<'a>(&'a MemoryGate, u64);

impl MemoryWait<'_> {
    /// Block until a permit is released. Drop any scheduler locks first.
    pub fn wait(self) {
        let live = lock_ignoring_poison(&self.0.live);
        drop(
            self.0
                .changed
                .wait_while(live, |s| s.generation == self.1)
                .unwrap_or_else(|e| e.into_inner()),
        );
    }
}

impl MemoryGate {
    /// Shared by all callers linked to this instance of rspool, across pools.
    pub fn process() -> &'static Self {
        static GATE: std::sync::OnceLock<MemoryGate> = std::sync::OnceLock::new();
        GATE.get_or_init(Self::default)
    }

    /// Sample (resident bytes, process limit) under the admission lock.
    /// The sample must not call into this gate. A job can grow by up to
    /// `optional` bytes from the space left after its estimate, divided
    /// among up to `parallelism` jobs of the same size that fit.
    pub fn try_acquire(
        &self,
        estimate: u64,
        optional: u64,
        parallelism: usize,
        sample: impl FnOnce() -> (u64, Option<u64>),
    ) -> Result<MemoryPermit<'_>, MemoryWait<'_>> {
        let mut live = lock_ignoring_poison(&self.live);
        let (resident, limit) = sample();
        let used = live.jobs.iter().fold(0u64, |a, j| a.saturating_add(j.0));
        let ceiling = live.jobs.iter().fold(limit, |l, j| l.min(j.1));
        let outside = live.outside.max(resident.saturating_sub(used));
        let room = ceiling
            .unwrap_or(0)
            .saturating_sub(outside.saturating_add(used));
        let fit = room / estimate.max(1);
        if !live.jobs.is_empty() && fit == 0 {
            return Err(MemoryWait(self, live.generation));
        }
        let slots = fit.clamp(1, parallelism.max(1) as u64) as usize;
        let extra = optional.min((room / slots as u64).saturating_sub(estimate));
        let claim = (estimate + extra, limit);
        live.outside = outside;
        live.jobs.push(claim);
        let running = live.jobs.len();
        let permit = MemoryPermit {
            gate: self,
            claim,
            resident,
            outside,
            running,
            slots,
        };
        drop(live);
        rsprobe::max!(DEBUG, "admitted_bytes", used.saturating_add(claim.0));
        rsprobe::max!(DEBUG, "concurrent_jobs", running);
        Ok(permit)
    }

    /// Wait for a job with no optional storage. Each retry samples memory again.
    pub fn acquire(
        &self,
        estimate: u64,
        sample: impl Fn() -> (u64, Option<u64>),
    ) -> MemoryPermit<'_> {
        loop {
            match self.try_acquire(estimate, 0, 1, &sample) {
                Ok(p) => return p,
                Err(wait) => wait.wait(),
            }
        }
    }
}

impl MemoryPermit<'_> {
    /// Estimate plus the optional bytes granted to this job.
    pub fn bytes(&self) -> u64 {
        self.claim.0
    }
}

impl Drop for MemoryPermit<'_> {
    fn drop(&mut self) {
        let mut live = lock_ignoring_poison(&self.gate.live);
        let i = live
            .jobs
            .iter()
            .position(|&j| j == self.claim)
            .expect("a live permit");
        live.jobs.swap_remove(i);
        if live.jobs.is_empty() {
            live.outside = 0;
        }
        live.generation = live.generation.wrapping_add(1);
        drop(live);
        self.gate.changed.notify_all();
    }
}
