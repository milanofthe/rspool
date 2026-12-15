//! What sections, the tasks of a scope and joins cost on a pool of a given
//! size, with its workers awake or after a pause, how nested sections share
//! it, which width is fastest for a given work, and how a streaming kernel
//! scales with the width. The record (level DEBUG) goes to the file named by
//! `RSPROBE_RECORD`, one line per case to stderr.
//!
//!     cargo run --release --example sections -- threads=12 [key=value ...]
//!
//! Keys (defaults in brackets):
//! - `threads`: the pool's threads [8]
//! - `cases`: the cases to run, comma separated
//!   [section,scope,join,steal,tail,forest,short]; `costs`, `choice` and
//!   `stream` run only when named
//! - `widths`: the widths of `section`, `choice` and `stream`: `pow2` for
//!   2, 4, 8, ... and the pool's threads, `all` for every width, `none`
//!   for none (`choice` then times only the width the dispatch gives) [pow2]
//! - `pause_us`: the serial work on the calling thread before each section
//!   of `section` and `choice`, comma separated; 0 finds the workers awake,
//!   more than `SPIN` asleep [0]
//! - `piece_us`: the busy times of a section's pieces, comma separated
//!   [0,5,50]
//! - `rounds`: timed sections per width and busy time, after a quarter as
//!   many untimed [4000]
//! - `pools`: further pools of `threads` built one after the other by
//!   `costs` [0]
//! - `work_us`: the serial work of the sections of `choice`, comma
//!   separated [1,3,10,30,100,1000]
//! - `pieces`: the pieces of a section of `choice` [threads]
//! - `choice_ms`: about the time `choice` spends per work and width; never
//!   more than `rounds` sections [50]
//! - `stream_mb`: the size of each of the two arrays of `stream` [512]
//! - `tasks`: tasks per scope [200000]
//! - `depth`: the depth of the recursion of joins, `2^depth - 1` joins [18]
//! - `steal_ms`: how long the case `steal` runs [2000]
//! - `trees`: the trees of the case `forest` [20]
//! - `calls`: the calls per timing of the case `short` [1000000]
//!
//! Cases, in this order:
//! - `costs`: what a section costs on `k` threads for every `k` as the lent
//!   pool's dispatch has it (measured when the pool started) and its break
//!   even, then the same for `pools` further pools.
//! - `section`: per pause, busy time and width `k`, the time of
//!   `run_width(k, k)`
//!   with `k` pieces of that busy time less the time of one piece alone,
//!   median and 10/90 percentiles over the rounds, and the pieces per
//!   section that ran on the calling thread (`own`, one where every helper
//!   took a piece).
//! - `choice`: per pause and work, the time of a section of `pieces` equal
//!   pieces of that work in total (busy by a count of steps, not the clock)
//!   on every width of `widths` and on one thread, median and 10/90
//!   percentiles; then the fastest of them, and the width the lent pool's
//!   dispatch gives the work with the time of the section run at it
//!   (`Work::run`).
//! - `stream`: per width `k`, the time of a dot product of two arrays of
//!   `stream_mb` each, cut into `k` pieces of one range each (median of 10),
//!   and the bandwidth it reads at.
//! - `scope`: ns per empty task, best of 7, for tasks spawned from the
//!   scope's body (`fan`) and for a chain in which each task spawns the
//!   next. On the pool (`scope` with infinite work, so it goes wide), then
//!   on a pool of one, where `rspool::scope` runs serially (`serial`).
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
//! - `forest` (sections inside the tasks of a scope, the shape of a sparse
//!   factorization's task tree): a binary tree of 32767 tasks of 2 us, a
//!   task spawned once both of its children ran, the leaves from the scope's
//!   body; every 64th task opens a section of as many pieces of 20 us as the
//!   pool has threads (`ranges` with infinite work) while the other threads
//!   run tasks. The wall time per tree (median and 10/90 percentiles over the
//!   trees) against the work over the threads, and the time of a section on
//!   the thread that opened it.
//! - `short`: ns per call (best of 7) of the calls that stay on the calling
//!   thread because their work, the least positive one, is not worth a
//!   second thread: `chunks_mut` of 16 items, `Work::run` and `map` of 4
//!   pieces, `run_width` of 4 pieces at width 1, `join`, `scope` with two
//!   tasks, `enter`, and reading `threads` and `dispatch`. On the lent pool,
//!   then with `Serial` lent, the pool of a one-thread run.

mod common;

use common::{busy, quantiles, Steps};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::Relaxed};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

fn us(x: u64) -> Duration {
    Duration::from_micros(x)
}

fn us_per_call(rounds: usize, pause: Duration, f: &mut dyn FnMut()) -> Vec<f64> {
    for _ in 0..rounds / 4 {
        busy(pause);
        f();
    }
    (0..rounds)
        .map(|_| {
            busy(pause);
            let t = Instant::now();
            f();
            t.elapsed().as_secs_f64() * 1e6
        })
        .collect()
}

fn least_ns_per_item(items: usize, f: &mut dyn FnMut()) -> f64 {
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

fn sections(threads: usize, widths: &[usize], pauses: &[u64], piece_us: &[u64], rounds: usize) {
    let _s = rsprobe::scope!("sections");
    let me = std::thread::current().id();
    for &pause in pauses {
        for &p in piece_us {
            let piece = us(p);
            let alone = quantiles(&mut us_per_call(rounds, us(pause), &mut || busy(piece)))[0];
            for &k in widths {
                let own = AtomicUsize::new(0);
                let f = |_: usize| {
                    if std::thread::current().id() == me {
                        own.fetch_add(1, Relaxed);
                    }
                    busy(piece);
                };
                let mut t = us_per_call(rounds, us(pause), &mut || rspool::run_width(k, k, &f));
                let [m, lo, hi] = quantiles(&mut t);
                eprintln!(
                    "section threads {threads} pause {pause} us piece {p} us (alone {alone:.2}) k {k}: +{:.3} us [{:.3}..{:.3}], own {:.2}",
                    m - alone,
                    lo - alone,
                    hi - alone,
                    own.load(Relaxed) as f64 / (rounds + rounds / 4) as f64,
                );
            }
        }
    }
}

fn costs(label: &str, d: &rspool::Dispatch) {
    let c: Vec<String> = (2..=d.threads())
        .map(|k| format!("{:.3}", d.cost(k) * 1e-3))
        .collect();
    eprintln!(
        "costs {label}: break even {:.3} us, cost(k) in us for k from 2: {}",
        d.break_even() * 1e-3,
        c.join(" ")
    );
}

struct Choice<'a> {
    threads: usize,
    widths: &'a [usize],
    pauses: &'a [u64],
    work_us: &'a [f64],
    pieces: usize,
    rounds: usize,
    budget: Duration,
}

fn choice(c: &Choice<'_>, steps: &Steps) {
    let _s = rsprobe::scope!("choice");
    let d = rspool::dispatch();
    let p = c.pieces;
    for &pause in c.pauses {
        for &w in c.work_us {
            let rounds =
                ((c.budget.as_secs_f64() * 1e6 / (w + pause as f64)) as usize).clamp(1, c.rounds);
            let piece_ns = w * 1e3 / p as f64;
            let f = |_: usize| steps.run(piece_ns);
            let mut best = (0, f64::INFINITY);
            for k in std::iter::once(1).chain(c.widths.iter().copied().filter(|&k| k <= p)) {
                let mut t = us_per_call(rounds, us(pause), &mut || rspool::run_width(p, k, &f));
                let [m, lo, hi] = quantiles(&mut t);
                eprintln!(
                    "choice threads {} pause {pause} us work {w} us pieces {p} k {k}: {m:.3} us [{lo:.3}..{hi:.3}]",
                    c.threads
                );
                if m < best.1 {
                    best = (k, m);
                }
            }
            let chosen = d.width(w * 1e3, p);
            let work = rspool::Work::ns(w * 1e3);
            let mut t = us_per_call(rounds, us(pause), &mut || work.run(p, &f));
            let [m, lo, hi] = quantiles(&mut t);
            eprintln!(
                "choice threads {} pause {pause} us work {w} us pieces {p}: fastest k {} ({:.3} us), dispatch k {chosen}: {m:.3} us [{lo:.3}..{hi:.3}]",
                c.threads, best.0, best.1
            );
        }
    }
}

fn stream(threads: usize, widths: &[usize], mb: usize) {
    let _s = rsprobe::scope!("stream");
    let n = (mb << 20) / std::mem::size_of::<f64>();
    let x: Vec<f64> = (0..n).map(|i| (i % 7) as f64).collect();
    let y: Vec<f64> = (0..n).map(|i| (i % 5) as f64).collect();
    let dot = |r: std::ops::Range<usize>| {
        let mut s = [0.0f64; 8];
        for (a, b) in x[r.clone()]
            .as_chunks::<8>()
            .0
            .iter()
            .zip(y[r].as_chunks::<8>().0)
        {
            for j in 0..8 {
                s[j] += a[j] * b[j];
            }
        }
        s.iter().sum::<f64>()
    };
    for k in std::iter::once(1).chain(widths.iter().copied()) {
        let mut t = us_per_call(10, Duration::ZERO, &mut || {
            rspool::run_width(k, k, &|i| {
                std::hint::black_box(dot(n * i / k..n * (i + 1) / k));
            })
        });
        let [m, lo, hi] = quantiles(&mut t);
        eprintln!(
            "stream threads {threads} k {k}: {m:.0} us [{lo:.0}..{hi:.0}], {:.1} GB/s",
            (2 * n * std::mem::size_of::<f64>()) as f64 / m * 1e-3
        );
    }
}

type Body<'a> = dyn Fn(&dyn rspool::Spawn<'_>) + Sync + 'a;

fn scopes(label: &str, n: usize, scope: &dyn Fn(&Body<'_>)) {
    let _s = rsprobe::scope!("scope");
    let fanned = least_ns_per_item(n, &mut || scope(&|sc| fan(sc, n)));
    let chained = least_ns_per_item(n, &mut || scope(&|sc| chain(sc, n)));
    eprintln!("scope {label}: fan {fanned:.0} ns, chain {chained:.0} ns per empty task (best of 7, {n} tasks)");
}

fn wide_scope(sc: &Body<'_>) {
    rspool::scope(rspool::Work::ns(f64::INFINITY), |s| sc(s))
}

fn join_costs(threads: usize, depth: u32) {
    let _s = rsprobe::scope!("join");
    let n = (1usize << depth) - 1;
    let below = rspool::dispatch().break_even() / 2.0;
    let base = least_ns_per_item(n, &mut || {
        std::hint::black_box(plain(depth));
    });
    let alone = least_ns_per_item(n, &mut || {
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
    let wide = least_ns_per_item(n, &mut || {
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

struct Tree {
    pending: Vec<AtomicUsize>,
    task: Duration,
    every: usize,
    width: usize,
    piece: Duration,
    sections: Mutex<Vec<f64>>,
}

fn tree_node<'s>(sc: &dyn rspool::Spawn<'s>, i: usize, tree: &'s Tree) {
    busy(tree.task);
    if i.is_multiple_of(tree.every) {
        let t = Instant::now();
        rspool::ranges(tree.width, rspool::Work::ns(f64::INFINITY), |r| {
            r.for_each(|_| busy(tree.piece))
        });
        let us = t.elapsed().as_secs_f64() * 1e6;
        tree.sections.lock().unwrap().push(us);
    }
    if i > 0 {
        let parent = (i - 1) / 2;
        if tree.pending[parent].fetch_sub(1, Relaxed) == 1 {
            sc.spawn(Box::new(move |sc: &dyn rspool::Spawn<'s>| {
                tree_node(sc, parent, tree)
            }));
        }
    }
}

fn forest(threads: usize, rounds: usize) {
    let _s = rsprobe::scope!("forest");
    let (height, task_us, every, piece_us) = (15, 2, 64, 20);
    let nodes = (1usize << height) - 1;
    let leaves = nodes / 2..nodes;
    let mut walls = Vec::new();
    let mut sections = Vec::new();
    for _ in 0..rounds {
        let tree = Tree {
            pending: (0..nodes)
                .map(|i| AtomicUsize::new(if i < leaves.start { 2 } else { 0 }))
                .collect(),
            task: us(task_us),
            every,
            width: threads,
            piece: us(piece_us),
            sections: Mutex::new(Vec::new()),
        };
        let tree = &tree;
        let t = Instant::now();
        rspool::scope(rspool::Work::ns(f64::INFINITY), |sc| {
            for leaf in leaves.clone() {
                sc.spawn(Box::new(move |sc: &dyn rspool::Spawn<'_>| {
                    tree_node(sc, leaf, tree)
                }));
            }
        });
        walls.push(t.elapsed().as_secs_f64() * 1e3);
        sections.extend(tree.sections.lock().unwrap().drain(..));
    }
    let per_tree = sections.len() / rounds;
    let work_ms = (nodes as u64 * task_us + (per_tree * threads) as u64 * piece_us) as f64 * 1e-3;
    let [m, lo, hi] = quantiles(&mut walls);
    let [s, slo, shi] = quantiles(&mut sections);
    eprintln!(
        "forest threads {threads}: wall {m:.2} ms [{lo:.2}..{hi:.2}] (work/threads {:.2} ms), sections {s:.1} us [{slo:.1}..{shi:.1}] ({per_tree} per tree of {nodes} tasks of {task_us} us, {threads} pieces of {piece_us} us, {piece_us} us on all threads, {} us alone)",
        work_ms / threads as f64,
        piece_us * threads as u64,
    );
}

#[inline(never)]
fn small_kernel(x: &mut [f64], y: &[f64], work: rspool::Work<'_>) {
    rspool::chunks_mut(x, 1, work, |i, part| {
        for (o, &v) in part.iter_mut().zip(&y[i..]) {
            *o = o.mul_add(0.5, v);
        }
    });
}

fn short(label: &str, calls: usize) {
    let _s = rsprobe::scope!("short");
    let least = rspool::Work::ns(f64::MIN_POSITIVE);
    let (mut x, y) = (vec![1.0; 16], vec![0.25; 16]);
    let piece = |i: usize| {
        std::hint::black_box(i);
    };
    let row = |name: &str, f: &mut dyn FnMut()| {
        let ns = least_ns_per_item(calls, &mut || {
            for _ in 0..calls {
                f();
            }
        });
        eprintln!("short {label} {name}: {ns:.1} ns per call (best of 7, {calls} calls)");
    };
    row("chunks_mut 16", &mut || {
        small_kernel(std::hint::black_box(&mut x), &y, least)
    });
    row("Work::run 4", &mut || least.run(4, &piece));
    row("run_width 4 at 1", &mut || rspool::run_width(4, 1, &piece));
    row("map 4", &mut || {
        std::hint::black_box(rspool::map(4, least, |i| i));
    });
    row("join", &mut || {
        std::hint::black_box(rspool::join(
            least,
            || std::hint::black_box(1),
            || std::hint::black_box(2),
        ));
    });
    row("scope 2 tasks", &mut || {
        rspool::scope(least, |s| {
            s.spawn(Box::new(|_: &dyn rspool::Spawn<'_>| ()));
            s.spawn(Box::new(|_: &dyn rspool::Spawn<'_>| ()));
        })
    });
    row("enter", &mut || {
        std::hint::black_box(rspool::enter(least, || std::hint::black_box(1)));
    });
    row("threads", &mut || {
        std::hint::black_box(rspool::threads());
    });
    row("dispatch", &mut || {
        std::hint::black_box(rspool::dispatch());
    });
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
    let list = |k: &str, d: &str| -> Vec<f64> {
        get(k, d)
            .split(',')
            .map(|v| v.parse().expect("comma separated numbers"))
            .collect()
    };
    let whole = |v: Vec<f64>| -> Vec<u64> { v.into_iter().map(|x| x as u64).collect() };
    let cases = get("cases", "section,scope,join,steal,tail,forest,short");
    let runs = |c: &str| cases.split(',').any(|x| x == c);
    let widths: Vec<usize> = match get("widths", "pow2").as_str() {
        "all" => (2..=threads).collect(),
        "pow2" => (1..)
            .map(|e| 1usize << e)
            .take_while(|&k| k < threads)
            .chain([threads])
            .collect(),
        "none" => Vec::new(),
        w => panic!("widths={w}: pow2, all or none"),
    };
    let pauses = whole(list("pause_us", "0"));
    let piece_us = whole(list("piece_us", "0,5,50"));
    let pools = num("pools", "0") as usize;
    let work_us = list("work_us", "1,3,10,30,100,1000");
    let pieces = num("pieces", &threads.to_string()) as usize;
    let budget = Duration::from_millis(num("choice_ms", "50"));
    let stream_mb = num("stream_mb", "512") as usize;
    let rounds = num("rounds", "4000") as usize;
    let tasks = num("tasks", "200000") as usize;
    let depth = num("depth", "18") as u32;
    let steal_for = Duration::from_millis(num("steal_ms", "2000"));
    let trees = num("trees", "20") as usize;
    let calls = num("calls", "1000000") as usize;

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
            if runs("costs") {
                costs("lent pool", &rspool::dispatch());
                for i in 0..pools {
                    let w = rspool::Workers::new(threads).expect("the worker threads");
                    costs(&format!("pool {i}"), &rspool::Pool::dispatch(&w));
                }
            }
            if runs("section") {
                sections(threads, &widths, &pauses, &piece_us, rounds);
            }
            if runs("choice") {
                let c = Choice {
                    threads,
                    widths: &widths,
                    pauses: &pauses,
                    work_us: &work_us,
                    pieces,
                    rounds,
                    budget,
                };
                choice(&c, &Steps::measured());
            }
            if runs("stream") {
                stream(threads, &widths, stream_mb);
            }
            if runs("scope") {
                scopes(&format!("threads {threads}"), tasks, &wide_scope);
            }
            if runs("join") {
                join_costs(threads, depth);
            }
            if runs("steal") {
                steal(threads, steal_for);
            }
            if runs("tail") {
                tail(threads);
            }
            if runs("forest") {
                forest(threads, trees);
            }
            if runs("short") {
                short(&format!("threads {threads}"), calls);
            }
        });
        if runs("scope") {
            let one: Arc<dyn rspool::Pool> =
                Arc::new(rspool::Workers::new(1).expect("the pool of one"));
            rspool::install(one, || {
                scopes("threads 1 serial", tasks, &wide_scope);
            });
        }
        if runs("short") {
            rspool::install(Arc::new(rspool::Serial), || short("Serial", calls));
        }
    }
    if let Ok(path) = std::env::var("RSPROBE_RECORD") {
        std::fs::write(path, ctx.record().to_string()).expect("the record written");
    }
}
