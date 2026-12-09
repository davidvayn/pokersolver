#[allow(dead_code)]
#[path = "../examples/support/continuation.rs"]
mod continuation;
#[allow(dead_code)]
#[path = "../examples/support/fixtures.rs"]
mod fixtures;
#[allow(dead_code)]
#[path = "../examples/support/recipe.rs"]
mod recipe;
use continuation::{Method, Options};

#[test]
fn matched_adapters_pass_original_game_responses_on_the_same_exact_spots() {
    for id in fixtures::PRIMARY {
        let family = fixtures::prepare(id);
        let p = &family.problems[0];
        for method in [Method::Reconstruction, Method::MultiValued] {
            let r = continuation::solve(p, method, Options::default());
            assert!(r.quality.qualified, "{id} {method:?}: {:?}", r.quality);
            assert!(r.quality.nash_conv_bb <= p.pot_bb * Options::default().full_target_fraction);
            assert!(
                r.quality.positive_cfv_increase_bb
                    <= p.pot_bb * Options::default().gadget_target_fraction + 1e-12
            );
        }
    }
}

#[test]
fn insufficient_training_cannot_report_a_quality_pass() {
    let family = fixtures::prepare("river-dry");
    let p = &family.problems[0];
    for method in [Method::Reconstruction, Method::MultiValued] {
        let r = continuation::solve(
            p,
            method,
            Options {
                gadget_target_fraction: 1e-15,
                full_target_fraction: 1e-15,
                max_updates: 1,
            },
        );
        assert!(!r.quality.qualified);
    }
}

#[test]
fn public_arrivals_and_compact_recipes_preserve_exact_whole_game_values() {
    let family = fixtures::prepare("turn-8-stream");
    assert_eq!(family.problems.len(), 48);
    let recipe = recipe::Recipe::from_family(&family);
    let game = recipe.validate();
    let encoded = serde_json::to_string(&recipe).unwrap();
    assert!(
        !encoded.contains("\"bet\"")
            && !encoded.contains("\"joint\"")
            && !encoded.contains("\"calledValue\"")
    );
    let mut blocked = false;
    let mut total = 0.0;
    for (i, original) in family.problems.iter().enumerate() {
        let compact = recipe.materialize(&game, i);
        assert!(compact.blueprint.is_none());
        assert_eq!(compact.rows, 8);
        assert_eq!(compact.cols, 8);
        assert_eq!(compact.joint, original.joint);
        assert_eq!(compact.check_value, original.check_value);
        assert_eq!(compact.called_value, original.called_value);
        assert_eq!(compact.take_value, original.take_value);
        blocked |= compact.row_mass.iter().any(|w| *w == 0.0);
        let a = continuation::solve(original, Method::Reconstruction, Options::default());
        let b = continuation::solve(&compact, Method::Reconstruction, Options::default());
        assert_eq!(
            serde_json::to_value(&a).unwrap(),
            serde_json::to_value(&b).unwrap()
        );
        assert!(b.quality.qualified);
        total += b.chance_weight * b.quality.nash_conv_bb;
    }
    assert!(
        blocked,
        "future-card-blocked holdings must remain represented as zero-mass rows"
    );
    assert!(
        total
            <= game.starting_pot() as f64 / game.spec.units_per_bb as f64
                * Options::default().full_target_fraction
    );
    let mut changed = recipe.clone();
    changed.children[0].take_value[0] += 0.1;
    assert!(std::panic::catch_unwind(|| changed.validate()).is_err());
    let mut missing = recipe.clone();
    missing.children.pop();
    assert!(std::panic::catch_unwind(|| missing.validate()).is_err());
}

#[test]
fn pairwise_full_game_best_responses_match_independent_pure_plan_enumeration() {
    for id in fixtures::PRIMARY {
        let f = fixtures::prepare(id);
        let p = &f.problems[0];
        let base = p.blueprint.as_ref().unwrap();
        let val = |q: &continuation::Policy| -> f64 {
            (0..p.rows)
                .flat_map(|i| (0..p.cols).map(move |j| (i, j)))
                .map(|(i, j)| {
                    let k = i * p.cols + j;
                    p.joint[k]
                        * (q.check[i]
                            * ((1.0 - q.bet[j]) * p.check_value[k]
                                + q.bet[j] * q.call[i] * p.called_value[k])
                            + (1.0 - q.check[i])
                                * ((1.0 - q.facing_call[j]) * p.pot_bb
                                    + q.facing_call[j] * p.called_value[k]))
                })
                .sum()
        };
        for q in [
            base.clone(),
            continuation::Policy {
                check: vec![0.0, 1.0],
                call: vec![1.0, 0.0],
                bet: vec![1.0, 0.0],
                facing_call: vec![0.0, 1.0],
            },
        ] {
            let mut hi = f64::NEG_INFINITY;
            let mut lo = f64::INFINITY;
            for plan in 0..16 {
                let mut row = q.clone();
                let mut col = q.clone();
                for h in 0..2 {
                    row.check[h] = ((plan >> (h * 2)) & 1) as f64;
                    row.call[h] = ((plan >> (h * 2 + 1)) & 1) as f64;
                    col.bet[h] = ((plan >> (h * 2)) & 1) as f64;
                    col.facing_call[h] = ((plan >> (h * 2 + 1)) & 1) as f64;
                }
                hi = hi.max(val(&row));
                lo = lo.min(val(&col));
            }
            let (profile, nash) = p.full_values(&q);
            assert!((profile - val(&q)).abs() < 1e-12);
            assert!((nash - (hi - lo)).abs() < 1e-12);
        }
    }
}

#[test]
fn a_larger_action_tree_is_rejected_instead_of_silently_reduced() {
    let f = fixtures::prepare("river-dry");
    let p = &f.problems[0];
    let mut spec = fixtures::specification("river-dry");
    spec.betting.streets[2].bets[0].push(postflop_core::rules::Size::To { chips: 1000 });
    let g = spec.validate().unwrap();
    assert!(std::panic::catch_unwind(|| fixtures::materialize(
        "off-tree",
        &g,
        p.board.clone(),
        &f.source_strategy_key,
        p.retained.clone()
    ))
    .is_err());
}

#[test]
fn regenerated_strength_kernels_match_every_exact_pair_and_settlement() {
    for id in ["fresh-8-monotone", "fresh-16-connected"] {
        let f = fixtures::prepare(id);
        let p = &f.problems[0];
        let g = fixtures::specification(id).validate().unwrap();
        let combos = postflop_core::cards::all_combos();
        let wager = format!("wager:{}", g.spec.stacks[0]);
        for called in [false, true] {
            let mut state = g.root();
            for a in if called {
                vec![wager.as_str(), "call"]
            } else {
                vec!["check", "check"]
            } {
                state = state.play(a, &g.spec.betting).unwrap();
            }
            for k in 0..p.rows * p.cols {
                if p.joint[k] == 0.0 {
                    continue;
                }
                let a = combos[g.spec.ranges[0][k / p.cols].combo_key as usize];
                let b = combos[g.spec.ranges[1][k % p.cols].combo_key as usize];
                let net = postflop_core::payoff::settle(&g, &state, Some([a.cards(), b.cards()]))
                    .unwrap()
                    .unwrap()
                    .net_chips[0] as f64
                    / g.spec.units_per_bb as f64;
                assert_eq!(
                    net.to_bits(),
                    if called {
                        p.called_value[k]
                    } else {
                        p.check_value[k]
                    }
                    .to_bits()
                );
            }
        }
    }
}

#[test]
fn safety_summaries_remain_counterfactual_at_zero_own_trunk_reach() {
    let f = fixtures::prepare("river-dry");
    let mut p = f.problems[0].clone();
    let old = p.take_value.clone();
    let bet = p.blueprint.as_ref().unwrap().bet.clone();
    let before = p.counterfactual(&bet);
    p.retained.check.fill(0.0);
    let mut source = p.blueprint.take().unwrap();
    source.check.fill(0.0);
    p.baseline_nash_conv_bb = p.full_values(&source).1;
    p.blueprint = Some(source);
    p.validate();
    assert_eq!(before, p.counterfactual(&bet));
    assert_eq!(old, p.take_value);
}
