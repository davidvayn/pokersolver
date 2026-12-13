#[allow(dead_code)]
#[path = "../examples/support/cfrd.rs"]
mod cfrd;
use cfrd::{Context, Options, Tree};
use postflop_core::river::{RiverSolve, SolveOptions};

#[test]
fn a_source_free_recipe_reconstructs_a_strategic_turn_game() {
    let spec = cfrd::specification("turn-dry");
    let mut ctx = Context::new(spec.clone());
    let state = ctx.game.root();
    let mut tree = Tree::build(&mut ctx, state, true);
    assert_eq!(
        tree.cuts(),
        3,
        "two bet/call lines plus check/check must reach river chance"
    );
    let options = Options {
        trunk_updates: 16,
        child_max_updates: 128,
        recovery_max_updates: 512,
        ..Options::default()
    };
    tree.train(&mut ctx, &options, options.trunk_updates);
    let recipe = tree.freeze(spec, options.clone());
    let bytes = serde_json::to_vec(&recipe).unwrap();
    assert!(!String::from_utf8_lossy(&bytes).contains("regret"));
    let decoded: cfrd::Recipe = serde_json::from_slice(&bytes).unwrap();
    assert_eq!(decoded.key, recipe.key);
    let (mut a, mut t) = decoded.restore();
    let av = t.evaluate(&mut a, &options);
    assert!(av.nash().is_finite() && av.nash() >= -1e-10);
    assert!((av.profile.iter().flatten().sum::<f64>()).abs() < 1e-10);
    let (mut b, mut u) = recipe.restore();
    let bv = u.evaluate(&mut b, &options);
    assert_eq!(av.profile, bv.profile);
    assert_eq!(av.best, bv.best);
    let mut corrupted = recipe.clone();
    corrupted.updates += 1;
    assert!(std::panic::catch_unwind(|| corrupted.restore()).is_err());
    let missing = recipe.self_consistent_missing_record();
    assert!(std::panic::catch_unwind(|| missing.restore()).is_err());
    assert!(std::panic::catch_unwind(
        std::panic::AssertUnwindSafe(|| t.train(&mut a, &options, 1))
    )
    .is_err());
    let mut changed = options.clone();
    changed.recovery_max_updates = 16;
    assert!(std::panic::catch_unwind(
        std::panic::AssertUnwindSafe(|| u.evaluate(&mut b, &changed))
    )
    .is_err());
}

#[test]
fn source_free_strategic_turn_passes_the_original_nashconv_target() {
    let spec = cfrd::specification("turn-dry");
    let mut ctx = Context::new(spec.clone());
    let state = ctx.game.root();
    let mut tree = Tree::build(&mut ctx, state, true);
    let options = Options {
        trunk_updates: 512,
        ..Options::default()
    };
    tree.train(&mut ctx, &options, 512);
    assert_eq!(ctx.child_limit_hits, 0);
    let recipe = tree.freeze(spec, options.clone());
    drop(tree);
    drop(ctx);
    let (mut ctx, mut tree) = recipe.restore();
    let v = tree.evaluate(&mut ctx, &options);
    assert!(v.nash() <= ctx.pot_bb() * 0.005, "{}", v.nash());
    assert_eq!(ctx.recovery_gadget_limit_hits, 0);
    assert_eq!(ctx.recovery_limit_hits, 0);
}

#[test]
fn independent_pairwise_responses_and_allin_runouts_match_the_production_engine() {
    for spot in [
        "turn-dry",
        "turn-flush",
        "flop-dry",
        "flop-fresh-high",
        "flop-fresh-connected",
        "flop-fresh-monotone",
    ] {
        let spec = cfrd::specification(spot);
        let mut dense = RiverSolve::new(spec.clone(), SolveOptions::default()).unwrap();
        dense.step(16).unwrap();
        let reference = dense.check().unwrap();
        let dump = dense.policy_dump().unwrap();
        let mut ctx = Context::new(spec);
        assert_eq!(ctx.game.key, reference.game_key);
        let state = ctx.game.root();
        let mut tree = Tree::build(&mut ctx, state, false);
        assert_eq!(tree.cuts(), 0);
        tree.import_oracle(&ctx, &dump);
        let v = tree.evaluate(&mut ctx, &Options::default());
        assert!(
            (v.nash() - reference.quality.nash_conv_bb).abs() < 1e-10,
            "{spot}: {} vs {}",
            v.nash(),
            reference.quality.nash_conv_bb
        );
        for p in 0..2 {
            assert!(
                (v.profile[p].iter().sum::<f64>() + ctx.pot_bb() / 2.0
                    - reference.quality.profile_value_bb[p])
                    .abs()
                    < 1e-10
            );
        }
    }
}

#[test]
fn fresh_flop_fixtures_change_only_the_board_and_preserve_exact_support() {
    let mut common = serde_json::to_value(cfrd::specification("flop-paired")).unwrap();
    common["board"] = serde_json::Value::Null;
    let mut keys = std::collections::HashSet::new();
    for (spot, board) in [
        ("flop-fresh-high", [48, 37, 22]),
        ("flop-fresh-connected", [16, 21, 26]),
        ("flop-fresh-monotone", [2, 18, 34]),
    ] {
        let spec = cfrd::specification(spot);
        assert_eq!(spec.board, board);
        let game = spec.clone().validate().unwrap();
        assert!(game.spec.ranges.iter().all(|r| r.len() == 2));
        assert!(keys.insert(game.key));
        let mut input = serde_json::to_value(spec).unwrap();
        input["board"] = serde_json::Value::Null;
        assert_eq!(input, common, "{spot}: no range/action/stack changes");
    }
}

#[test]
fn discarded_children_optimize_counterfactual_values_at_zero_own_reach() {
    let mut ctx = Context::new(cfrd::specification("turn-dry"));
    let (v, error) = Tree::test_zero_reach_child(&mut ctx);
    assert!(
        v.profile[0][0].abs() > 0.0,
        "zero own reach must not zero the hand's counterfactual utility"
    );
    assert!(error <= 0.002, "residual {error}");
}

#[test]
fn moving_the_cut_before_public_chance_preserves_the_trained_trunk() {
    let spec = cfrd::specification("turn-dry");
    let mut policies = None;
    for before in [false, true] {
        let options = Options {
            trunk_updates: 4,
            child_max_updates: 32,
            cut_before_river: before,
            ..Options::default()
        };
        let mut ctx = Context::new(spec.clone());
        ctx.cut_before_river = before;
        let state = ctx.game.root();
        let mut tree = Tree::build(&mut ctx, state, true);
        assert_eq!(tree.cuts(), if before { 3 } else { 144 });
        tree.train(&mut ctx, &options, 4);
        let recipe = tree.freeze(spec.clone(), options);
        if let Some(expected) = &policies {
            assert_eq!(expected, &recipe.trunk_rows());
        } else {
            policies = Some(recipe.trunk_rows());
        }
    }
}
