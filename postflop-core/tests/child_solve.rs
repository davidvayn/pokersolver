#[allow(dead_code)]
#[path = "../examples/support/cfrd.rs"]
mod cfrd;
use cfrd::small_lp::{solve, Failure};
use cfrd::{ChildSolver, Context, Options, Tree};
#[test]
fn primal_dual_and_phase_one_are_checked() {
    let s = solve(
        &[vec![1.0, 1.0], vec![1.0, 0.0], vec![0.0, 1.0]],
        &[4.0, 2.0, 3.0],
        &[3.0, 2.0],
    )
    .unwrap();
    assert!((s.value - 10.0).abs() < 1e-9);
    assert_eq!(s.primal, vec![2.0, 2.0]);
    assert_eq!(s.dual, vec![2.0, 1.0, 0.0]);
    let s = solve(&[vec![-1.0], vec![1.0]], &[-1.0, 2.0], &[1.0]).unwrap();
    assert!((s.value - 2.0).abs() < 1e-9);
    assert_eq!(
        solve(&[vec![1.0], vec![-1.0]], &[0.0, -1.0], &[1.0]).unwrap_err(),
        Failure::Infeasible
    );
    assert_eq!(
        solve(&[vec![-1.0]], &[0.0], &[1.0]).unwrap_err(),
        Failure::Unbounded
    );
}
#[test]
fn mixed_game_dual_prices_are_the_opponents_realization_plan() {
    // x is a simplex; v+ - v- is a free game-value variable.
    let payoff = [[0.0, -1.0, 2.0], [1.0, 0.0, -2.0], [-2.0, 2.0, 0.0]];
    let mut a = vec![
        vec![1.0, 1.0, 1.0, 0.0, 0.0],
        vec![-1.0, -1.0, -1.0, 0.0, 0.0],
    ];
    for j in 0..3 {
        a.push(vec![-payoff[0][j], -payoff[1][j], -payoff[2][j], 1.0, -1.0]);
    }
    let s = solve(&a, &[1.0, -1.0, 0.0, 0.0, 0.0], &[0.0, 0.0, 0.0, 1.0, -1.0]).unwrap();
    for (x, e) in s.primal[..3].iter().zip([0.4, 0.4, 0.2]) {
        assert!((x - e).abs() < 1e-9);
    }
    for (y, e) in s.dual[2..].iter().zip([0.4, 0.4, 0.2]) {
        assert!((y - e).abs() < 1e-9);
    }
    assert!(s.value.abs() < 1e-9);
}

#[test]
fn sequence_children_preserve_zero_own_reach_and_tiny_positive_rows() {
    for reach in [
        [vec![1.0, 1.0], vec![1.0, 1.0]],
        [vec![0.0, 1.0], vec![1.0, 0.0]],
        [vec![1e-300, 1.0], vec![0.2, 0.8]],
        [vec![0.0, 0.0], vec![1.0, 1.0]],
        [vec![0.0, 0.0], vec![0.0, 0.0]],
    ] {
        let mut ctx = Context::new(cfrd::specification("turn-dry"));
        let (_, error) =
            Tree::child_probe(&mut ctx, reach.clone(), ChildSolver::SequenceForm, 2048);
        assert!(error <= 0.002, "reach={reach:?} error={error}");
        assert_eq!(ctx.lp_attempts, 1);
        assert_eq!(ctx.lp_attempts, ctx.lp_successes + ctx.lp_fallbacks);
    }
    let mut ctx = Context::new(cfrd::specification("turn-dry"));
    let (v, error) = Tree::child_probe(
        &mut ctx,
        [vec![0.0, 1.0], vec![1.0, 1.0]],
        ChildSolver::SequenceForm,
        2048,
    );
    assert!(v.profile[0][0].abs() > 0.0);
    assert!(error < 1e-8);
    assert_eq!(ctx.lp_successes, 1);
}

#[test]
fn a_sequence_budget_refusal_uses_the_original_solver_not_a_smaller_tree() {
    let mut spec = cfrd::specification("turn-dry");
    spec.stacks = [20000; 2];
    spec.betting.min_bet = 1;
    spec.last_full_raise = 1;
    spec.betting.max_raises = Some(3);
    let sizes = vec![
        postflop_core::rules::Size::To { chips: 1000 },
        postflop_core::rules::Size::To { chips: 3000 },
        postflop_core::rules::Size::To { chips: 9000 },
    ];
    spec.betting.streets[2].bets = [sizes.clone(), sizes.clone()];
    let raises = vec![
        postflop_core::rules::Size::Pot { basis_points: 5000 },
        postflop_core::rules::Size::Pot {
            basis_points: 10000,
        },
        postflop_core::rules::Size::Pot {
            basis_points: 20000,
        },
    ];
    spec.betting.streets[2].raises = [raises.clone(), raises];
    let mut ctx = Context::new(spec);
    let (v, error) = Tree::child_probe(
        &mut ctx,
        [vec![1.0; 2], vec![1.0; 2]],
        ChildSolver::SequenceForm,
        16,
    );
    assert_eq!(ctx.lp_fallbacks, 1);
    assert_eq!(ctx.lp_successes, 0);
    assert!(error.is_finite());
    assert!(v.profile.iter().flatten().all(|x| x.is_finite()));
}

#[test]
fn dcfr_control_keeps_its_existing_frozen_recipe_identity() {
    let spec = cfrd::specification("turn-dry");
    let mut ctx = Context::new(spec.clone());
    let state = ctx.game.root();
    let mut tree = Tree::build(&mut ctx, state, true);
    let options = Options {
        trunk_updates: 8,
        ..Options::default()
    };
    tree.train(&mut ctx, &options, 8);
    assert_eq!(
        tree.freeze(spec, options).key,
        "1c062a2b760624461f0f6998cdc6c1396db3e5b0553255d3b27f686e3be636dc"
    );
}

#[test]
fn every_river_and_joint_zero_deviations_still_have_counterfactual_responses() {
    let mut ctx = Context::new(cfrd::specification("turn-dry"));
    let board = ctx.game.spec.board.clone();
    let all = postflop_core::cards::all_combos();
    let overlap = (0..2)
        .flat_map(|i| (0..2).map(move |j| (i, j)))
        .find(|(i, j)| {
            all[ctx.game.spec.ranges[0][*i].combo_key as usize]
                .overlaps(all[ctx.game.spec.ranges[1][*j].combo_key as usize])
        })
        .unwrap();
    let mut reach = [vec![0.0; 2], vec![0.0; 2]];
    reach[0][overlap.0] = 1.0;
    reach[1][overlap.1] = 1.0;
    for card in (0..52).filter(|c| !board.contains(c)) {
        let (v, error) = Tree::child_probe_card(
            &mut ctx,
            reach.clone(),
            ChildSolver::SequenceForm,
            2048,
            card,
        );
        assert!(error < 1e-8, "card={card} error={error}");
        if card == 28 {
            assert!(
                v.profile.iter().flatten().any(|x| x.abs() > 1e-8),
                "zero joint reach does NOT imply zero counterfactual values"
            );
        }
    }
    assert_eq!(ctx.lp_successes, 48);
    assert_eq!(ctx.lp_fallbacks, 0);
}

#[test]
fn deterministic_matrix_sweep_checks_both_players_not_only_lp_objective() {
    let mut seed = 17u64;
    for sample in 0..40 {
        let rows = 2 + sample % 4;
        let cols = 2 + (sample / 4) % 4;
        let matrix: Vec<Vec<_>> = (0..rows)
            .map(|_| {
                (0..cols)
                    .map(|_| {
                        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                        ((seed >> 32) % 11) as f64 - 5.0
                    })
                    .collect()
            })
            .collect();
        let mut a = vec![vec![0.0; rows + 2]; 2];
        for i in 0..rows {
            a[0][i] = 1.0;
            a[1][i] = -1.0;
        }
        for j in 0..cols {
            let mut r: Vec<_> = (0..rows).map(|i| -matrix[i][j]).collect();
            r.extend([1.0, -1.0]);
            a.push(r);
        }
        let mut b = vec![0.0; cols + 2];
        b[0] = 1.0;
        b[1] = -1.0;
        let mut c = vec![0.0; rows + 2];
        c[rows] = 1.0;
        c[rows + 1] = -1.0;
        let s = solve(&a, &b, &c).unwrap();
        let x = &s.primal[..rows];
        let y = &s.dual[2..];
        assert!((x.iter().sum::<f64>() - 1.0).abs() < 1e-9);
        assert!((y.iter().sum::<f64>() - 1.0).abs() < 1e-9);
        let hi = (0..rows)
            .map(|i| (0..cols).map(|j| matrix[i][j] * y[j]).sum::<f64>())
            .fold(f64::NEG_INFINITY, f64::max);
        let lo = (0..cols)
            .map(|j| (0..rows).map(|i| matrix[i][j] * x[i]).sum::<f64>())
            .fold(f64::INFINITY, f64::min);
        assert!(hi - lo < 1e-8, "sample={sample}: gap {}", hi - lo);
    }
}

#[test]
fn sequence_children_pass_all_unchanged_turn_gates_after_json_recovery() {
    for spot in ["turn-dry", "turn-paired", "turn-flush"] {
        let spec = cfrd::specification(spot);
        let mut ctx = Context::new(spec.clone());
        let state = ctx.game.root();
        let mut tree = Tree::build(&mut ctx, state, true);
        let options = Options {
            trunk_updates: 1024,
            child_solver: ChildSolver::SequenceForm,
            ..Options::default()
        };
        tree.train(&mut ctx, &options, 1024);
        assert_eq!(ctx.child_limit_hits, 0);
        assert!(ctx.lp_successes > 0);
        let encoded = serde_json::to_vec(&tree.freeze(spec, options.clone())).unwrap();
        let recipe: cfrd::Recipe = serde_json::from_slice(&encoded).unwrap();
        drop(tree);
        drop(ctx);
        let (mut ctx, mut tree) = recipe.restore();
        let values = tree.evaluate(&mut ctx, &options);
        assert!(
            values.nash() <= ctx.pot_bb() * 0.005,
            "{spot}: {}",
            values.nash()
        );
        assert_eq!(ctx.recovery_gadget_limit_hits, 0, "{spot}");
        assert_eq!(ctx.recovery_limit_hits, 0, "{spot}");
    }
}

#[test]
fn dcfr_keeps_every_action_when_rows_outgrow_inline_storage() {
    let mut spec = cfrd::specification("turn-dry");
    spec.stacks = [20000; 2];
    let bets = (1..=16)
        .map(|i| postflop_core::rules::Size::To { chips: i * 1000 })
        .collect::<Vec<_>>();
    spec.betting.streets[2].bets = [bets.clone(), bets];
    let mut ctx = Context::new(spec);
    let betting = &ctx.game.spec.betting;
    let river = ctx
        .game
        .root()
        .play("check", betting)
        .unwrap()
        .play("check", betting)
        .unwrap()
        .deal(28, betting)
        .unwrap();
    let mut tree = Tree::build(&mut ctx, river, false);
    tree.train(&mut ctx, &Options::default(), 16);
    let (_, _, actions, policy) = tree.audit_node(0);
    assert_eq!(actions.len(), 18); // check, 16 bets, shove
    let policy = policy.unwrap();
    assert_eq!(policy.len(), 36);
    for row in policy.chunks_exact(18) {
        assert!(row.iter().all(|&x| x > 0.0));
        assert!((row.iter().sum::<f64>() - 1.0).abs() < 1e-12);
    }
}
