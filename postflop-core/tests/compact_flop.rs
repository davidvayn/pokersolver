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

        for schedule in [COMPACT_SCHEDULE, ACCELERATED_SCHEDULE] {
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
        for schedule in [COMPACT_SCHEDULE, ACCELERATED_SCHEDULE] {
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
fn compact_frozen_standard_result_matches_independent_pairwise_responses() {
    assert_frozen_standard_result_matches_pairs(COMPACT_SCHEDULE, WIDE_FLOP_COMPACT_ALGORITHM);
}

#[test]
fn accelerated_frozen_standard_result_matches_independent_pairwise_responses() {
    assert_frozen_standard_result_matches_pairs(ACCELERATED_SCHEDULE, ACCELERATED_ALGORITHM);
}

fn assert_frozen_standard_result_matches_pairs(schedule: &str, algorithm: &str) {
    let game = representative_game();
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
