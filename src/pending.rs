//! A value a job running elsewhere sets once (a background job's result),
//! which other threads read when it is there or wait for a while.

use std::sync::{Condvar, Mutex, OnceLock};
use std::time::Duration;

use crate::lock_ignoring_poison;

/// A value set once, read without a lock once set, and waited for with a
/// timeout until then.
#[derive(Default)]
pub struct Pending<T> {
    value: OnceLock<T>,
    lock: Mutex<()>,
    set: Condvar,
}

impl<T> Pending<T> {
    pub const fn new() -> Self {
        Pending {
            value: OnceLock::new(),
            lock: Mutex::new(()),
            set: Condvar::new(),
        }
    }

    /// Set the value and wake the threads waiting for it; `false` and
    /// `value` dropped where it was set already.
    pub fn set(&self, value: T) -> bool {
        let _held = lock_ignoring_poison(&self.lock);
        let first = self.value.set(value).is_ok();
        self.set.notify_all();
        first
    }

    /// The value, where it is set.
    pub fn get(&self) -> Option<&T> {
        self.value.get()
    }

    /// The value, waiting for it at most `timeout`.
    pub fn wait(&self, timeout: Duration) -> Option<&T> {
        let held = lock_ignoring_poison(&self.lock);
        let _ = self
            .set
            .wait_timeout_while(held, timeout, |_| self.value.get().is_none());
        self.value.get()
    }
}
