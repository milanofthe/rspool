use rspool::MemoryBudget;
use std::sync::Barrier;

#[test]
fn simultaneous_claims_share_one_limit() {
    let budget = MemoryBudget::new(100);
    let start = Barrier::new(4);
    let claims = std::thread::scope(|s| {
        let handles: Vec<_> = (0..4)
            .map(|_| {
                s.spawn(|| {
                    start.wait();
                    budget.reserve(0, 40)
                })
            })
            .collect();
        handles
            .into_iter()
            .map(|h| h.join().unwrap())
            .collect::<Vec<_>>()
    });
    let mut sizes: Vec<_> = claims.iter().map(|r| r.bytes()).collect();
    sizes.sort_unstable();
    assert_eq!(sizes, [0, 20, 40, 40]);
    assert_eq!(budget.usage().used, 100);
    drop(claims);
    assert_eq!(budget.usage().used, 0);
}

#[test]
fn a_new_limit_preserves_owners_and_counts_mandatory_storage() {
    let budget = MemoryBudget::new(100);
    let mut cache = budget.reserve(10, 70);
    budget.set_limit(60);
    let other = budget.reserve(20, 40);
    assert_eq!(other.bytes(), 20);
    assert_eq!(budget.usage().used, 100);
    cache.shrink_to(10);
    cache.absorb(budget.reserve(0, 70));
    assert_eq!(cache.bytes(), 40);
    assert_eq!(budget.usage().used, 60);
    drop(other);
    assert_eq!(budget.usage().used, 40);
}

#[test]
fn an_interrupted_fill_releases_its_reservation() {
    let budget = MemoryBudget::new(usize::MAX);
    let _kept = budget.reserve(1, 0);
    let result = std::panic::catch_unwind(|| {
        let extra = budget.reserve(0, usize::MAX);
        assert_eq!(extra.bytes(), usize::MAX - 1);
        panic!("fill interrupted");
    });
    assert!(result.is_err());
    assert_eq!(budget.usage().used, 1);
}

#[test]
fn process_memory_queries_return_positive_values() {
    let (rss, peak) = rspool::resident_memory();
    assert!(rss > 0);
    assert!(peak >= rss);
    assert!(rspool::available_memory().is_some_and(|a| a > 0));
}
