//! What sections, the tasks of a scope and joins cost on a pool of a given
//! size, with its workers awake, and how nested sections share it. The
//! record (level DEBUG) goes to the file named by `RSPROBE_RECORD`, one line
//! per case to stderr.
//!
//!     cargo run --release --example sections -- threads=12 [key=value ...]
//!
//! Keys (defaults in brackets):
//! - `threads`: the pool's threads [8]
//! - `piece_us`: the busy times of a section's pieces, comma separated
//!   [0,5,50]
//! - `rounds`: timed sections per width and busy time, after a quarter as
//!   many untimed [4000]
//! - `tasks`: tasks per scope [200000]
//! - `depth`: the depth of the recursion of joins, `2^depth - 1` joins [18]
//! - `steal_ms`: how long the case `steal` runs [2000]
//!
//! Cases, in this order:
//! - `section`: per busy time and width `k`, the time of `run_width(k, k)`
//!   with `k` pieces of that busy time less the time of one piece alone,
//!   median and 10/90 percentiles over the rounds, and the pieces per
//!   section that ran on the calling thread (`own`, one where every helper
//!   took a piece).
//! - `scope`: ns per empty task, best of 7, for tasks spawned from the
//!   scope's body (`fan`) and for a chain in which each task spawns the
//!   next. On the pool (`scope` with infinite work, so it goes wide), then
//!   with the pool dropped on a pool of one: `rspool::scope` there, which
//!   runs serially (`serial`), and `Pool::scope` of one `Workers` thread
//!   called directly (`queue`), which runs the tasks through the pool's
//!   queue without the lent pool's wrapper.
//! - `join`: ns per join of a balanced recursion of `depth` levels, best of
//!   7: the plain recursion without joins, joins with half the pool's break
//!   even as work (serial) on the calling thread alone and in every piece of
//!   a section as wide as the pool (median and 10/90 percentiles over the
//!   pieces), and joins with infinite work (always wide).
//! - `steal` (nested sections): an outer section of two branches. Branch 0
//!   opens sections of 16 pieces of 20 us, branch 1 sections of 8 pieces of
//!   5 ms. A thread of branch 0 that runs a piece of branch 1 while it waits
//!   for its own section returns late: branch 0's section times (median,
//!   p99, max), the share of its time in sections over half a long piece,
//!   and the time of one such section alone on the branch's threads.
//! - `tail` (nested sections): an outer section of 12 pieces, piece `i` a
//!   chain of `40 * (i + 1) / 12` steps, a step an inner section of 8 pieces
//!   of 200 us and then 100 us on the piece's thread. The wall time against
//!   the work over the threads and against the longest chain, and the threads
//!   busy on average.

mod common;

use common::{busy, quantiles};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::Relaxed};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

fn us(x: u64) -> Duration {
    Duration::from_micros(x)
}

fn us_per_call(rounds: usize, f: &mut dyn FnMut()) -> Vec<f64> {
    for _ in 0..rounds / 4 {
        f();
    }
    (0..rounds)
        .map(|_| {
            let t = Instant::now();
            f();
            t.elapsed().as_secs_f64() * 1e6
        })
        .collect()
}

fn least_ns_per_item(items: usize, f: &dyn Fn()) -> f64 {
    (0..7)
        .map(|_| {
            let t = Instant::now();
            f();
            t.elapsed().as_nanos() as f64 / items as f64
        })
        .fold(f64::INFINITY, f64::min)
}

fn chain<'s>(sc: &dyn rspool::Spawn<'s>, left: usize) {
    if left > 1 {
        sc.spawn(Box::new(move |sc: &dyn rspool::Spawn<'s>| {
            chain(sc, left - 1)
        }));
    }
}

fn fan<'s>(sc: &dyn rspool::Spawn<'s>, n: usize) {
    for _ in 0..n {
        sc.spawn(Box::new(|_: &dyn rspool::Spawn<'s>| ()));
    }
}

fn joins(depth: u32, work: f64) -> u64 {
    if depth == 0 {
        return 1;
    }
    let (a, b) = rspool::join(
        rspool::Work::ns(work),
        || joins(depth - 1, work),
        || joins(depth - 1, work),
    );
    a + b
}

fn plain(depth: u32) -> u64 {
    if depth == 0 {
        return 1;
    }
    std::hint::black_box(plain(depth - 1)) + std::hint::black_box(plain(depth - 1))
}

fn on_share(n: usize, f: &rspool::Piece<'_>) {
    rspool::run_width(n, rspool::threads(), f)
}

fn sections(threads: usize, piece_us: &[u64], rounds: usize) {
    let _s = rsprobe::scope!("sections");
    let widths: Vec<usize> = (1..)
        .map(|e| 1usize << e)
        .take_while(|&k| k < threads)
        .chain([threads])
        .collect();
    let me = std::thread::current().id();
    for &p in piece_us {
        let piece = us(p);
        let alone = quantiles(&mut us_per_call(rounds, &mut || busy(piece)))[0];
        for &k in &widths {
            let own = AtomicUsize::new(0);
            let f = |_: usize| {
                if std::thread::current().id() == me {
                    own.fetch_add(1, Relaxed);
                }
                busy(piece);
            };
            let mut t = us_per_call(rounds, &mut || rspool::run_width(k, k, &f));
            let [m, lo, hi] = quantiles(&mut t);
            eprintln!(
                "section threads {threads} piece {p} us (alone {alone:.2}) k {k}: +{:.2} us [{:.2}..{:.2}], own {:.2}",
                m - alone,
                lo - alone,
                hi - alone,
                own.load(Relaxed) as f64 / (rounds + rounds / 4) as f64,
            );
        }
    }
}

type Body<'a> = dyn Fn(&dyn rspool::Spawn<'_>) + Sync + 'a;

fn scopes(label: &str, n: usize, scope: &dyn Fn(&Body<'_>)) {
    let _s = rsprobe::scope!("scope");
    let fanned = least_ns_per_item(n, &|| scope(&|sc| fan(sc, n)));
    let chained = least_ns_per_item(n, &|| scope(&|sc| chain(sc, n)));
    eprintln!("scope {label}: fan {fanned:.0} ns, chain {chained:.0} ns per empty task (best of 7, {n} tasks)");
}

fn wide_scope(sc: &Body<'_>) {
    rspool::scope(rspool::Work::ns(f64::INFINITY), |s| sc(s))
}

fn join_costs(threads: usize, depth: u32) {
    let _s = rsprobe::scope!("join");
    let n = (1usize << depth) - 1;
    let below = rspool::dispatch().break_even() / 2.0;
    let base = least_ns_per_item(n, &|| {
        std::hint::black_box(plain(depth));
    });
    let alone = least_ns_per_item(n, &|| {
        std::hint::black_box(joins(depth, below));
    });
    let per_piece = Mutex::new(Vec::new());
    for _ in 0..7 {
        rspool::run_width(threads, threads, &|_| {
            let t = Instant::now();
            std::hint::black_box(joins(depth, below));
            let ns = t.elapsed().as_nanos() as f64 / n as f64;
            per_piece.lock().unwrap().push(ns);
        });
    }
    let [m, lo, hi] = quantiles(&mut per_piece.into_inner().unwrap());
    let wide = least_ns_per_item(n, &|| {
        std::hint::black_box(joins(depth, f64::INFINITY));
    });
    eprintln!(
        "join threads {threads}: plain recursion {base:.1} ns; below break-even ({below:.0} ns of work) alone {alone:.1} ns, on all {threads} threads at once {m:.1} ns [{lo:.1}..{hi:.1}]; always wide {wide:.1} ns per join (depth {depth})"
    );
}

fn steal(threads: usize, run_for: Duration) {
    let _s = rsprobe::scope!("steal");
    let (short, short_us, long, long_us) = (16, 20, 8, 5000);
    let times = Mutex::new(Vec::new());
    on_share(2, &|b| {
        let start = Instant::now();
        while start.elapsed() < run_for {
            if b == 0 {
                let t = Instant::now();
                on_share(short, &|_| busy(us(short_us)));
                times.lock().unwrap().push(t.elapsed().as_secs_f64() * 1e3);
            } else {
                on_share(long, &|_| busy(us(long_us)));
            }
        }
    });
    let mut t = times.into_inner().unwrap();
    let late = long_us as f64 * 0.5e-3;
    let total = t.iter().fold(0.0, |s, x| s + x);
    let lost = t.iter().filter(|&&x| x > late).fold(0.0, |s, x| s + x);
    let n = t.len();
    let [m, _, _] = quantiles(&mut t);
    let q = |p: f64| t[((n - 1) as f64 * p).round() as usize];
    let branch = (threads / 2).max(1);
    eprintln!(
        "steal threads {threads}: branch 0 sections {n}, median {m:.3} ms, p99 {:.3} ms, max {:.2} ms, {:.1} % of its time in sections over {late:.1} ms (alone on {branch} threads {:.3} ms)",
        q(0.99),
        q(1.0),
        100.0 * lost / total,
        short.div_ceil(branch) as f64 * short_us as f64 * 1e-3,
    );
}

fn tail(threads: usize) {
    let _s = rsprobe::scope!("tail");
    let (slices, steps, nodes, node_us, judge_us) = (12, 40, 8, 200, 100);
    let busy_ns = AtomicU64::new(0);
    let worked = |d: Duration| {
        busy(d);
        busy_ns.fetch_add(d.as_nanos() as u64, Relaxed);
    };
    let t = Instant::now();
    on_share(slices, &|i| {
        for _ in 0..steps * (i + 1) / slices {
            on_share(nodes, &|_| worked(us(node_us)));
            worked(us(judge_us));
        }
    });
    let wall = t.elapsed().as_secs_f64();
    let work = busy_ns.load(Relaxed) as f64 * 1e-9;
    let longest = steps as f64 * (judge_us + node_us) as f64 * 1e-6;
    eprintln!(
        "tail threads {threads}: wall {wall:.3} s, work/threads {:.3} s, longest chain {longest:.3} s, threads busy {:.2}",
        work / threads as f64,
        work / wall,
    );
}

fn main() {
    let args: Vec<(String, String)> = std::env::args()
        .skip(1)
        .map(|a| {
            let (k, v) = a.split_once('=').expect("key=value");
            (k.to_string(), v.to_string())
        })
        .collect();
    let get = |k: &str, d: &str| {
        args.iter()
            .rev()
            .find(|(a, _)| a == k)
            .map_or(d.to_string(), |(_, v)| v.clone())
    };
    let num = |k: &str, d: &str| -> u64 { get(k, d).parse().expect("a number") };
    let threads = num("threads", "8") as usize;
    let piece_us: Vec<u64> = get("piece_us", "0,5,50")
        .split(',')
        .map(|p| p.parse().expect("busy times in us"))
        .collect();
    let rounds = num("rounds", "4000") as usize;
    let tasks = num("tasks", "200000") as usize;
    let depth = num("depth", "18") as u32;
    let steal_for = Duration::from_millis(num("steal_ms", "2000"));

    let ctx = rsprobe::Context::builder()
        .threshold(rsprobe::Level::DEBUG)
        .build();
    for (k, v) in [
        ("threads", threads as f64),
        ("rounds", rounds as f64),
        ("tasks", tasks as f64),
        ("depth", f64::from(depth)),
    ] {
        ctx.param(k, v);
    }
    {
        let _on = ctx.enter();
        let pool: Arc<dyn rspool::Pool> =
            Arc::new(rspool::Workers::new(threads).expect("the worker threads"));
        rspool::install(pool, || {
            sections(threads, &piece_us, rounds);
            scopes(&format!("threads {threads}"), tasks, &wide_scope);
            join_costs(threads, depth);
            steal(threads, steal_for);
            tail(threads);
        });
        let one: Arc<dyn rspool::Pool> =
            Arc::new(rspool::Workers::new(1).expect("the pool of one"));
        rspool::install(one.clone(), || {
            scopes("threads 1 serial", tasks, &wide_scope);
        });
        scopes("threads 1 queue", tasks, &|sc| {
            rspool::Pool::scope(&*one, &mut |s: &dyn rspool::Spawn<'_>| sc(s))
        });
    }
    if let Ok(path) = std::env::var("RSPROBE_RECORD") {
        std::fs::write(path, ctx.record().to_string()).expect("the record written");
    }
}
