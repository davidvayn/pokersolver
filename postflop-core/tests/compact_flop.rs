#[allow(dead_code)]
#[path = "../examples/support/cfrd.rs"]
mod cfrd;

use postflop_core::{
    cards::{all_combos, Combo},
    game::ComboWeight,
    river::{RiverSolve, Snapshot, WIDE_FLOP_COMPACT_ALGORITHM},
    rules::Size,
    GameSpec,
};
use serde_json::{json, Value};

const BUDGET_BYTES: u64 = 2 * 1024 * 1024 * 1024;
const STANDARD_POT_FRACTION: f64 = 0.005;
const COMPACT_SCHEDULE: &str = "wide-flop-compact";
const ACCELERATED_SCHEDULE: &str = "wide-flop-accelerated";
const ACCELERATED_ALGORITHM: &str = "exact-flop-turn-river-weighted-dcfr-accelerated-v1";
const PRIORITY_SCHEDULE: &str = "wide-flop-priority";
const PRIORITY_ALGORITHM: &str = "exact-flop-turn-river-weighted-dcfr-priority-v1";
const ADAPTIVE_SCHEDULE: &str = "wide-flop-adaptive";
const ADAPTIVE_ALGORITHM: &str = "exact-flop-turn-river-weighted-dcfr-adaptive-v1";
const SELECTIVE_SCHEDULE: &str = "wide-flop-selective";
const SELECTIVE_ALGORITHM: &str = "exact-flop-turn-river-weighted-dcfr-selective-v1";
const PACKED_SCHEDULES: [&str; 5] = [
    COMPACT_SCHEDULE,
    ACCELERATED_SCHEDULE,
    PRIORITY_SCHEDULE,
    ADAPTIVE_SCHEDULE,
    SELECTIVE_SCHEDULE,
];

#[test]
fn compact_plans_fit_the_full_rainbow_benchmark_tree_in_two_gib() {
    let fixture: Value = serde_json::from_str(include_str!(
        "../../data/postflop/dcfr-wide-2026-12-19.json"
    ))
    .unwrap();
    let mut game: GameSpec = serde_json::from_value(fixture["fixtures"]["128"].clone()).unwrap();
    let combos: Vec<_> = all_combos()
        .into_iter()
        .filter(|hand| hand.cards().iter().all(|card| !game.board.contains(card)))
        .collect();
    assert_eq!(combos.len(), 1176);

    for width in [512, 768, 1176] {
        game.ranges = [
            combos
                .iter()
                .take(width)
                .map(|&hand| weighted(hand))
                .collect(),
            combos
                .iter()
                .rev()
                .take(width)
                .map(|&hand| weighted(hand))
                .collect(),
        ];
        let classic = RiverSolve::plan(&request(&game, "classic", BUDGET_BYTES), 10).unwrap();
        assert!(!classic.fits);
        assert_eq!(classic.public_nodes_upper_bound, 338_654);

        for schedule in PACKED_SCHEDULES {
            let plan = RiverSolve::plan(&request(&game, schedule, BUDGET_BYTES), 10).unwrap();
            assert!(plan.fits, "{schedule} with {width} hands: {plan:?}");
            assert_eq!(plan.worker_threads, 10);
            assert_eq!(plan.maximum_private_rows, width);
            assert_eq!(plan.game_key, classic.game_key);
            assert_eq!(
                plan.public_nodes_upper_bound,
                classic.public_nodes_upper_bound
            );
            assert_eq!(
                plan.combo_action_cells_upper_bound,
                classic.combo_action_cells_upper_bound
            );

            let short =
                RiverSolve::plan(&request(&game, schedule, plan.estimated_peak_bytes - 1), 10)
                    .unwrap();
            assert_eq!(short.estimated_peak_bytes, plan.estimated_peak_bytes);
            assert!(!short.fits);
        }
    }
}

#[test]
fn compact_construction_enforces_the_exact_plan_budget() {
    let game = representative_game();
    let lanes = if cfg!(feature = "parallel") { 10 } else { 0 };
    with_lanes(lanes, || {
        for schedule in PACKED_SCHEDULES {
            let plan = RiverSolve::plan(&request(&game, schedule, BUDGET_BYTES), lanes).unwrap();
            let short = request(&game, schedule, plan.estimated_peak_bytes - 1);
            let error = RiverSolve::from_json(&short)
                .err()
                .expect("construction accepted one byte below its projection");
            assert_eq!(error.code, "memory-budget");

            let exact = request(&game, schedule, plan.estimated_peak_bytes);
            assert!(RiverSolve::plan(&exact, lanes).unwrap().fits);
            assert_eq!(
                RiverSolve::from_json(&exact).unwrap().game_key(),
                plan.game_key
            );
        }
    });
}

#[test]
fn compact_replay_matches_across_batch_boundaries_and_lanes() {
    let mut game = representative_game();
    // Eight OOP rows activate the parallel chance walk on that seat's update.
    game.ranges[0].extend(
        [[49, 36], [20, 21], [31, 30], [19, 4], [50, 42]].map(|[a, b]| weighted(Combo::new(a, b))),
    );
    let request = request(&game, COMPACT_SCHEDULE, BUDGET_BYTES);
    let baseline = with_lanes(0, || {
        let mut solve = RiverSolve::from_json(&request).unwrap();
        solve.step(5).unwrap();
        let early = solve.check().unwrap();
        assert_eq!(early.iterations, 5);
        // Keys recorded from the native compact schedule before acceleration.
        assert_eq!(
            early.strategy_key,
            "6d92ad128616a5d4857377e3d37c8af6b4fe92277b9b871f817ea3af18594338"
        );
        solve.step(11).unwrap();
        assert!(solve.snapshot().is_none());
        let snapshot = solve.check().unwrap();
        check_snapshot(&snapshot, &request, WIDE_FLOP_COMPACT_ALGORITHM, 0);
        assert_eq!(
            snapshot.strategy_key,
            "e7be743cb844658b6c1bb7f5c97be3fe5d4417f59610bd297acafddbc8a835af"
        );
        assert_close(snapshot.quality.nash_conv_bb, 0.13770592759464229);
        snapshot
    });
    assert_eq!(baseline.iterations, 16);

    let expected = frozen_snapshot(&baseline);
    assert_eq!(
        replay_snapshot(&request, WIDE_FLOP_COMPACT_ALGORITHM, 16, 0),
        expected
    );
    #[cfg(feature = "parallel")]
    assert_eq!(
        replay_snapshot(&request, WIDE_FLOP_COMPACT_ALGORITHM, 16, 10),
        expected
    );
}

#[test]
fn accelerated_wide_river_replay_matches_across_batch_boundaries_and_lanes() {
    let mut game = representative_game();
    // Two river wagers per opening with no raises enable the wide batch.
    // Checks on the earlier streets keep the complete ordered runout tree small.
    game.betting.streets[0].bets = [vec![], vec![]];
    game.betting.streets[2].bets[1] = game.betting.streets[2].bets[0].clone();
    set_wide_ranges(&mut game);
    let request = request(&game, ACCELERATED_SCHEDULE, BUDGET_BYTES);
    let plan = RiverSolve::plan(&request, 0).unwrap();
    assert!(plan.fits);
    assert_eq!(plan.maximum_private_rows, 259);

    let expected = with_lanes(0, || {
        let mut solve = RiverSolve::from_json(&request).unwrap();
        solve.step(1).unwrap();
        solve.step(1).unwrap();
        let snapshot = solve.check().unwrap();
        check_snapshot(&snapshot, &request, ACCELERATED_ALGORITHM, 0);
        assert_eq!(snapshot.board_contexts, 1 + 49 + 49 * 48);
        // Snapshot produced by the previous native accelerated release.
        assert_eq!(
            snapshot.strategy_key,
            "b7d15ea8d090ee46dfefd28ad22a9c1d1c4a6374c4c26456bc00e01ce2cf2775"
        );
        assert_close(snapshot.quality.nash_conv_bb, 0.24878112867067792);
        frozen_snapshot(&snapshot)
    });
    assert_eq!(
        replay_snapshot(&request, ACCELERATED_ALGORITHM, 2, 0),
        expected
    );
    #[cfg(feature = "parallel")]
    assert_eq!(
        replay_snapshot(&request, ACCELERATED_ALGORITHM, 2, 10),
        expected
    );
}

#[test]
fn priority_wide_called_histories_replay_across_batch_boundaries_and_lanes() {
    let snapshot = assert_wide_called_histories_replay(
        priority_game(),
        PRIORITY_SCHEDULE,
        PRIORITY_ALGORITHM,
        32,
    );
    // Recorded with the previous native priority release.
    assert_eq!(
        snapshot.strategy_key,
        "d693a327b0251747f48c8f29f434cad21fbaf4e038ec3b70840692a155581cf2"
    );
    assert_close(snapshot.quality.nash_conv_bb, 0.017240781903626323);
}

#[test]
fn adaptive_wide_called_histories_replay_across_batch_boundaries_and_lanes() {
    assert_wide_called_histories_replay(
        high_wager_game(),
        ADAPTIVE_SCHEDULE,
        ADAPTIVE_ALGORITHM,
        16,
    );
}

#[test]
fn selective_wide_called_histories_replay_across_batch_boundaries_and_lanes() {
    assert_wide_called_histories_replay(
        high_wager_game(),
        SELECTIVE_SCHEDULE,
        SELECTIVE_ALGORITHM,
        24,
    );
}

fn assert_wide_called_histories_replay(
    mut game: GameSpec,
    schedule: &str,
    algorithm: &str,
    iterations: u32,
) -> Snapshot {
    set_wide_ranges(&mut game);
    let ordinary =
        RiverSolve::plan(&request(&game, ACCELERATED_SCHEDULE, BUDGET_BYTES), 0).unwrap();
    let request = request(&game, schedule, BUDGET_BYTES);
    let plan = RiverSolve::plan(&request, 0).unwrap();
    assert!(plan.fits);
    assert_eq!(plan.maximum_private_rows, 259);
    assert_eq!(plan.game_key, ordinary.game_key);
    let snapshot = with_lanes(0, || {
        let mut solve = RiverSolve::from_json(&request).unwrap();
        solve.step(iterations - 8).unwrap();
        solve.check().unwrap();
        solve.step(8).unwrap();
        let snapshot = solve.check().unwrap();
        check_snapshot(&snapshot, &request, algorithm, 0);
        assert_eq!(snapshot.iterations, iterations);
        assert_eq!(snapshot.board_contexts, 1 + 49 + 49 * 48);
        assert_eq!(snapshot.nodes as u64, ordinary.public_nodes_upper_bound);
        assert_eq!(
            snapshot.combo_action_cells as u64,
            ordinary.combo_action_cells_upper_bound
        );
        snapshot
    });
    let lanes = if cfg!(feature = "parallel") { 10 } else { 0 };
    assert_eq!(
        replay_snapshot(&request, algorithm, iterations, lanes),
        frozen_snapshot(&snapshot)
    );
    snapshot
}

#[test]
fn priority_keeps_its_recorded_strategy_with_large_river_wagers() {
    let request = request(&high_wager_game(), PRIORITY_SCHEDULE, BUDGET_BYTES);
    let snapshot = replay_snapshot(&request, PRIORITY_ALGORITHM, 16, 0);
    assert_eq!(
        snapshot["strategyKey"],
        "f62de1383949cf88d5a181057e1e85ecd48064e284f2589d5eaf692adc926c29"
    );
    assert_close(
        snapshot["quality"]["nashConvBb"].as_f64().unwrap(),
        0.5223591406327555,
    );
}

#[test]
fn dropping_priority_training_allows_a_deterministic_fresh_solve() {
    let request = request(&priority_game(), PRIORITY_SCHEDULE, BUDGET_BYTES);
    let (previous, key) = with_lanes(0, || {
        let mut solve = RiverSolve::from_json(&request).unwrap();
        solve.step(24).unwrap();
        let snapshot = solve.check().unwrap();
        solve.step(1).unwrap();
        assert!(solve.snapshot().is_none());
        (frozen_snapshot(&snapshot), snapshot.strategy_key)
    });

    with_lanes(0, || {
        let mut solve = RiverSolve::from_json(&request).unwrap();
        assert_eq!(solve.iterations(), 0);
        assert!(solve.snapshot().is_none());
        assert_eq!(solve.view(&key, &[]).err().unwrap().code, "unfinished");
        solve.step(24).unwrap();
        let snapshot = solve.check().unwrap();
        check_snapshot(&snapshot, &request, PRIORITY_ALGORITHM, 0);
        assert_eq!(frozen_snapshot(&snapshot), previous);
    });
}

#[test]
fn accelerated_qualification_tracks_a_rebound_above_the_standard_target() {
    let request = request(&representative_game(), ACCELERATED_SCHEDULE, BUDGET_BYTES);
    with_lanes(0, || {
        let mut solve = RiverSolve::from_json(&request).unwrap();
        solve.step(34).unwrap();
        let first = solve.check().unwrap();
        check_snapshot(&first, &request, ACCELERATED_ALGORITHM, 0);
        assert_eq!(
            first.strategy_key,
            "07e210e6d8dc88f3526747f82c74167e805bbd82c6d4cd8d49efa36bda80a916"
        );
        assert!(first.quality.qualified);
        assert!(solve.view(&first.strategy_key, &[]).is_ok());

        solve.step(1).unwrap();
        assert!(solve.snapshot().is_none());
        let rebound = solve.check().unwrap();
        check_snapshot(&rebound, &request, ACCELERATED_ALGORITHM, 0);
        assert_eq!(
            rebound.strategy_key,
            "ca10a2ef45fe3ac5bf2044330d8f57cfca4c7bb26e19df7792accbb4edbf25e5"
        );
        assert!(!rebound.quality.qualified);
        assert_eq!(
            solve.view(&rebound.strategy_key, &[]).err().unwrap().code,
            "unfinished"
        );

        solve.step(5).unwrap();
        let recovered = solve.check().unwrap();
        check_snapshot(&recovered, &request, ACCELERATED_ALGORITHM, 0);
        assert!(recovered.quality.qualified);
        assert_eq!(
            solve.view(&first.strategy_key, &[]).err().unwrap().code,
            "strategy-key"
        );
        assert!(solve.view(&recovered.strategy_key, &[]).is_ok());
    });
}

#[test]
fn compact_frozen_standard_result_matches_independent_pairwise_responses() {
    assert_frozen_standard_result_matches_pairs(
        representative_game(),
        COMPACT_SCHEDULE,
        WIDE_FLOP_COMPACT_ALGORITHM,
    );
}

#[test]
fn accelerated_frozen_standard_result_matches_independent_pairwise_responses() {
    assert_frozen_standard_result_matches_pairs(
        representative_game(),
        ACCELERATED_SCHEDULE,
        ACCELERATED_ALGORITHM,
    );
}

#[test]
fn priority_frozen_standard_result_matches_independent_pairwise_responses() {
    assert_frozen_standard_result_matches_pairs(
        priority_game(),
        PRIORITY_SCHEDULE,
        PRIORITY_ALGORITHM,
    );
}

#[test]
fn adaptive_frozen_standard_result_matches_independent_pairwise_responses() {
    assert_frozen_standard_result_matches_pairs(
        high_wager_game(),
        ADAPTIVE_SCHEDULE,
        ADAPTIVE_ALGORITHM,
    );
}

#[test]
fn selective_frozen_standard_result_matches_independent_pairwise_responses() {
    let game = high_wager_game();
    // The river menu is eligible for the direct kernel, but each range
    // is too narrow. These walks must use the existing adaptive fallback.
    assert!(game.ranges.iter().all(|range| range.len() < 64));
    let fallback = replay_snapshot(
        &request(&game, ADAPTIVE_SCHEDULE, BUDGET_BYTES),
        ADAPTIVE_ALGORITHM,
        24,
        0,
    );
    let selective = replay_snapshot(
        &request(&game, SELECTIVE_SCHEDULE, BUDGET_BYTES),
        SELECTIVE_ALGORITHM,
        24,
        0,
    );
    assert_eq!(selective["gameKey"], fallback["gameKey"]);
    assert_eq!(selective["quality"], fallback["quality"]);
    assert_frozen_standard_result_matches_pairs(game, SELECTIVE_SCHEDULE, SELECTIVE_ALGORITHM);
}

fn assert_frozen_standard_result_matches_pairs(game: GameSpec, schedule: &str, algorithm: &str) {
    let request = request(&game, schedule, BUDGET_BYTES);
    with_lanes(0, || {
        let mut solve = RiverSolve::from_json(&request).unwrap();
        solve.step(16).unwrap();
        let mut snapshot = solve.check().unwrap();
        while !snapshot.quality.qualified && solve.iterations() < 256 {
            solve.step((256 - solve.iterations()).min(32)).unwrap();
            snapshot = solve.check().unwrap();
        }
        check_snapshot(&snapshot, &request, algorithm, 0);
        let quality = &snapshot.quality;
        assert!(quality.qualified, "{quality:?}");

        let view = solve.view(&snapshot.strategy_key, &[]).unwrap();
        assert_eq!(view.rows.len(), game.ranges[0].len());
        assert_eq!(view.actions.len(), 2);
        assert_close(
            view.rows
                .iter()
                .map(|row| row.posterior_weight * row.policy_ev_bb.unwrap())
                .sum(),
            quality.profile_value_bb[0],
        );

        let mut ctx = cfrd::Context::new(game);
        let root = ctx.game.root();
        let mut tree = cfrd::Tree::build(&mut ctx, root, false);
        assert_eq!(tree.cuts(), 0);
        tree.import_oracle(&ctx, &solve.policy_dump().unwrap());
        let values = tree.evaluate(&mut ctx, &cfrd::Options::default());
        let zero_sum_shift = ctx.pot_bb() / 2.0;
        for seat in 0..2 {
            assert_close(
                values.profile[seat].iter().sum::<f64>() + zero_sum_shift,
                quality.profile_value_bb[seat],
            );
            assert_close(
                values.best[seat].iter().sum::<f64>() + zero_sum_shift,
                quality.best_response_value_bb[seat],
            );
        }
        assert_close(values.nash(), quality.nash_conv_bb);
        assert!(values.nash() <= ctx.pot_bb() * STANDARD_POT_FRACTION);
    });
}

fn representative_game() -> GameSpec {
    let mut game = cfrd::specification("flop-fresh-high");
    game.ranges[0].push(weighted(Combo::new(44, 28)));
    game.betting.include_all_in = false;
    game.betting.streets[0].bets = [vec![Size::To { chips: 2000 }], vec![]];
    game.betting.streets[1].bets = [vec![], vec![]];
    game.betting.streets[2].bets = [
        vec![Size::To { chips: 1000 }, Size::To { chips: 2000 }],
        vec![Size::To { chips: 1000 }],
    ];
    game
}

fn priority_game() -> GameSpec {
    let mut game = representative_game();
    // Earlier wagers leave chips behind. Include four routes to the river:
    // neither street called, either called alone, and both called.
    game.stacks = [4000; 2];
    game.betting.streets[0].bets[0] = vec![Size::To { chips: 1000 }];
    game.betting.streets[1].bets[0] = vec![Size::To { chips: 1000 }];
    game.betting.streets[2].bets[1] = game.betting.streets[2].bets[0].clone();
    game
}

fn high_wager_game() -> GameSpec {
    let mut game = representative_game();
    // The river shove is 20 times the pot after checks and 9.75 times
    // the pot after a flop bet and call. Both histories allow two wagers.
    game.stacks = [40_000; 2];
    game.betting.streets[0].bets[0] = vec![Size::To { chips: 1000 }];
    game.betting.streets[2].bets =
        std::array::from_fn(|_| vec![Size::To { chips: 1000 }, Size::To { chips: 40_000 }]);
    game
}

fn set_wide_ranges(game: &mut GameSpec) {
    let combos: Vec<_> = all_combos()
        .into_iter()
        .filter(|hand| hand.cards().iter().all(|card| !game.board.contains(card)))
        .collect();
    game.ranges = [
        combos
            .iter()
            .step_by(4)
            .take(257)
            .copied()
            .map(weighted)
            .collect(),
        combos
            .iter()
            .rev()
            .step_by(4)
            .take(259)
            .copied()
            .map(weighted)
            .collect(),
    ];
}

fn weighted(hand: Combo) -> ComboWeight {
    ComboWeight {
        combo_key: hand.key() as u16,
        weight: (hand.key() % 17 + 1) as f64 / 17.0,
    }
}

fn request(game: &GameSpec, schedule: &str, budget: u64) -> String {
    json!({
        "game": game,
        "trainingSchedule": schedule,
        "options": {
            "memoryBudgetBytes": budget,
            "targetPotFraction": STANDARD_POT_FRACTION,
        },
    })
    .to_string()
}

fn check_snapshot(snapshot: &Snapshot, request: &str, algorithm: &str, lanes: usize) {
    let plan = RiverSolve::plan(request, lanes).unwrap();
    assert_eq!(snapshot.algorithm, algorithm);
    assert_eq!(snapshot.game_key, plan.game_key);
    assert_eq!(snapshot.estimated_peak_bytes, plan.estimated_peak_bytes);
    assert!(snapshot.nodes as u64 <= plan.public_nodes_upper_bound);
    assert!(snapshot.combo_action_cells as u64 <= plan.combo_action_cells_upper_bound);

    let quality = &snapshot.quality;
    assert_eq!(quality.requested_pot_fraction, STANDARD_POT_FRACTION);
    assert!(quality.probability_residual <= 1e-12);
    assert!(quality.conservation_residual_bb <= 1e-10);
    assert_eq!(
        quality.nash_conv_bb,
        quality.response_gain_bb.iter().sum::<f64>()
    );
    assert_eq!(
        quality.qualified,
        quality.attained_pot_fraction <= STANDARD_POT_FRACTION
    );
}

fn replay_snapshot(request: &str, algorithm: &str, iterations: u32, lanes: usize) -> Value {
    with_lanes(lanes, || {
        let mut solve = RiverSolve::from_json(request).unwrap();
        solve.step(iterations).unwrap();
        let snapshot = solve.check().unwrap();
        check_snapshot(&snapshot, request, algorithm, lanes);
        frozen_snapshot(&snapshot)
    })
}

fn frozen_snapshot(snapshot: &Snapshot) -> Value {
    let mut snapshot = serde_json::to_value(snapshot).unwrap();
    snapshot
        .as_object_mut()
        .unwrap()
        .remove("estimatedPeakBytes");
    snapshot
}

fn assert_close(actual: f64, expected: f64) {
    assert!((actual - expected).abs() <= 1e-10, "{actual} vs {expected}");
}

fn with_lanes<T: Send>(lanes: usize, run: impl FnOnce() -> T + Send) -> T {
    #[cfg(feature = "parallel")]
    {
        let threads = if lanes == 0 { 1 } else { lanes - 1 };
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(run)
    }
    #[cfg(not(feature = "parallel"))]
    {
        assert_eq!(lanes, 0);
        run()
    }
}
