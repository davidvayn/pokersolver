#[allow(dead_code)]
#[path = "../examples/support/cfrd.rs"]
mod cfrd;
#[allow(dead_code)]
#[path = "../examples/support/wall_budget.rs"]
mod wall_budget;
use std::time::Duration;
use wall_budget::WallBudget;

#[test]
fn validation_reserve_and_whole_update_cost_are_never_spent_on_training() {
    let mut b = WallBudget::new(30_000, 8_000, 8192);
    assert!(b.admit(Duration::from_millis(100)));
    b.observe(Duration::from_millis(500));
    b.observe(Duration::from_millis(200));
    assert_eq!(b.longest_ms(), 500.0);
    assert!(b.admit(Duration::from_millis(21_450)));
    assert!(!b.admit(Duration::from_millis(21_451)));
    assert_eq!(b.reserve_ms(), 8_000);
    assert_eq!(b.total_ms(), 30_000);
}
#[test]
fn exhausted_preparation_and_caps_do_not_invent_an_update() {
    let b = WallBudget::new(1, 1, 8192);
    assert!(!b.admit(Duration::ZERO));
    let mut b = WallBudget::new(100, 10, 1);
    b.observe(Duration::from_millis(1));
    assert!(!b.admit(Duration::from_millis(2)));
    assert_eq!(b.reason(), "update-cap");
    assert!(std::panic::catch_unwind(|| WallBudget::new(10, 11, 8192)).is_err());
}
#[test]
fn update_slicing_preserves_fixed_policy_identities_for_both_methods() {
    for solver in [cfrd::ChildSolver::Dcfr, cfrd::ChildSolver::SequenceForm] {
        let spec = cfrd::specification("turn-dry");
        let options = cfrd::Options {
            trunk_updates: 8,
            child_solver: solver,
            ..cfrd::Options::default()
        };
        let mut expected = None;
        for sliced in [false, true] {
            let mut ctx = cfrd::Context::new(spec.clone());
            let state = ctx.game.root();
            let mut t = cfrd::Tree::build(&mut ctx, state, true);
            if sliced {
                for _ in 0..8 {
                    t.train(&mut ctx, &options, 1);
                }
            } else {
                t.train(&mut ctx, &options, 8);
            }
            let key = t.freeze(spec.clone(), options.clone()).key;
            if let Some(e) = &expected {
                assert_eq!(e, &key);
            } else {
                expected = Some(key);
            }
        }
    }
}
