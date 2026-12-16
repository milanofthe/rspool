use rspool::MemoryGate;

#[test]
fn separate_pools_count_an_allocation_once_even_before_it_is_resident() {
    let gate = MemoryGate::default();
    let a = gate.acquire(50, || (20, Some(100)));
    assert!(gate.try_acquire(50, 0, 1, || (20, Some(200))).is_err());
    let b = gate
        .try_acquire(30, 50, 1, || (70, Some(100)))
        .ok()
        .unwrap();
    assert_eq!(b.outside, 20);
    assert_eq!(b.bytes(), 30);
    drop(a);
    assert!(gate.try_acquire(1, 0, 1, || (100, Some(100))).is_err());
    drop(b);
    assert_eq!(gate.acquire(100, || (0, Some(100))).outside, 0);
}

#[test]
fn release_wakes_a_late_waiter_even_on_unwind() {
    let gate = MemoryGate::default();
    let a = gate.acquire(20, || (0, None));
    let blocked = gate.try_acquire(1, 0, 1, || (0, Some(100))).err().unwrap();
    let _ = std::panic::catch_unwind(move || {
        let _a = a;
        panic!("job failed");
    });
    blocked.wait();
    let next = gate.acquire(80, || (20, Some(100)));
    assert_eq!(next.running, 1);
    assert!(gate.try_acquire(0, 0, 1, || (0, None)).is_err());
}

#[test]
fn concurrent_jobs_share_spare_capacity_and_the_tightest_limit() {
    let gate = MemoryGate::default();
    let sample = || (20, Some(100));
    let a = gate.try_acquire(35, u64::MAX, 2, sample).ok().unwrap();
    let b = gate
        .try_acquire(35, u64::MAX, 1, || (20, Some(200)))
        .ok()
        .unwrap();
    assert_eq!((a.slots, b.slots), (2, 1));
    assert_eq!((a.bytes(), b.bytes()), (40, 40));
    assert!(gate.try_acquire(1, 0, 1, sample).is_err());
}

#[test]
fn an_independent_thread_rechecks_memory_after_a_release() {
    let gate = MemoryGate::process();
    let a = gate.acquire(u64::MAX, || (0, Some(u64::MAX)));
    std::thread::scope(|s| {
        let (tx, rx) = std::sync::mpsc::channel();
        let other = s.spawn(move || {
            let permit = MemoryGate::process().acquire(1, || {
                tx.send(()).unwrap();
                (10, Some(40))
            });
            assert_eq!(permit.outside, 10);
        });
        rx.recv().unwrap();
        drop(a);
        other.join().unwrap();
    });
}

#[test]
fn the_worker_limit_respects_enclosing_sections_and_unwinds() {
    let pool = std::sync::Arc::new(rspool::Workers::new(4).unwrap());
    rspool::install(pool, || {
        rspool::with_threads(2, || {
            assert_eq!(rspool::threads(), 2);
            rspool::run_width(4, 4, &|_| {
                rspool::with_threads(4, || assert_eq!(rspool::threads(), 1))
            });
            let _ = std::panic::catch_unwind(|| rspool::with_threads(1, || panic!("stop")));
            assert_eq!(rspool::threads(), 2);
        });
        assert_eq!(rspool::threads(), 4);
    });
}
