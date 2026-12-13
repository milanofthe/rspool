//! What the examples share: a piece of a fixed busy time, and the median
//! and the 10/90 percentiles of a set of times.
#![allow(dead_code)]

use std::time::{Duration, Instant};

pub fn busy(d: Duration) {
    let t = Instant::now();
    while t.elapsed() < d {
        std::hint::spin_loop();
    }
}

pub fn quantiles(v: &mut [f64]) -> [f64; 3] {
    v.sort_by(f64::total_cmp);
    let q = |p: f64| v[((v.len() - 1) as f64 * p).round() as usize];
    [q(0.5), q(0.1), q(0.9)]
}
