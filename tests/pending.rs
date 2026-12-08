//! A pending value: absent until set, set once, and a waiter wakes when it
//! is set or when its timeout passes.

use std::sync::Arc;
use std::time::Duration;

use rspool::Pending;

#[test]
fn a_waiter_wakes_when_the_value_is_set_and_the_first_value_stays() {
    let p: Arc<Pending<u32>> = Arc::new(Pending::new());
    assert_eq!(p.get(), None);
    assert_eq!(p.wait(Duration::from_millis(1)), None, "the timeout passes");
    let setter = {
        let p = p.clone();
        std::thread::spawn(move || p.set(7))
    };
    assert_eq!(p.wait(Duration::from_secs(60)), Some(&7));
    assert!(setter.join().expect("the setter returns"));
    assert!(!p.set(8), "set once");
    assert_eq!(p.get(), Some(&7));
}
