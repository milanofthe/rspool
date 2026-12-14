//! What the examples share: a piece of a fixed busy time, by the clock or
//! by a count of steps, and the median and the 10/90 percentiles of a set of
//! times.
#![allow(dead_code)]

use std::time::{Duration, Instant};

pub fn busy(d: Duration) {
    let t = Instant::now();
    while t.elapsed() < d {
        std::hint::spin_loop();
    }
}

/// Busy work of a given length without a clock read in it, for pieces
/// shorter than one: a chain of dependent multiply-adds, at the steps per
/// ns measured on the calling thread.
pub struct Steps {
    per_ns: f64,
}

fn steps(n: u64) -> u64 {
    let mut x = 1u64;
    for _ in 0..n {
        x = std::hint::black_box(x.wrapping_mul(6364136223846793005).wrapping_add(1));
    }
    x
}

impl Steps {
    /// The rate of the fastest of three runs of 0.1 s or more.
    pub fn measured() -> Steps {
        let n = 1u64 << 22;
        let per_ns = (0..3)
            .map(|_| {
                let t = Instant::now();
                let mut done = 0;
                while t.elapsed() < Duration::from_millis(100) {
                    std::hint::black_box(steps(n));
                    done += n;
                }
                done as f64 / t.elapsed().as_nanos() as f64
            })
            .fold(0.0, f64::max);
        Steps { per_ns }
    }

    pub fn run(&self, ns: f64) {
        std::hint::black_box(steps((ns * self.per_ns) as u64));
    }
}

pub fn quantiles(v: &mut [f64]) -> [f64; 3] {
    v.sort_by(f64::total_cmp);
    let q = |p: f64| v[((v.len() - 1) as f64 * p).round() as usize];
    [q(0.5), q(0.1), q(0.9)]
}
