//! The pool a process holds: one of the threads asked for on first use,
//! kept by later uses whatever they ask, and replaced by `hold`.

#[test]
fn the_first_use_holds_the_pool_and_hold_replaces_it() {
    let first = rspool::held(3).expect("the workers start");
    assert_eq!(first.threads(), 3);
    assert_eq!(rspool::held(5).expect("held").threads(), 3);
    let old = std::sync::Arc::downgrade(&first);
    let (tx, rx) = std::sync::mpsc::channel();
    first.background(
        Box::new(move || {
            while old.strong_count() != 0 {
                std::thread::yield_now();
            }
            tx.send(rspool::held(0).expect("replacement").threads())
                .unwrap();
        }),
        false,
    );
    drop(first);
    rspool::hold(1).expect("serial");
    assert_eq!(rx.recv().unwrap(), 1);
    assert_eq!(rspool::held(5).expect("held").threads(), 1);
}
