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
const SCHEDULE: &str = "wide-flop-compact";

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
        let compact = RiverSolve::plan(&request(&game, SCHEDULE, BUDGET_BYTES), 10).unwrap();
        assert!(compact.fits, "{width} hands: {compact:?}");
        assert_eq!(compact.worker_threads, 10);
        assert_eq!(compact.maximum_private_rows, width);
        assert_eq!(compact.public_nodes_upper_bound, 338_654);

        let classic = RiverSolve::plan(&request(&game, "classic", BUDGET_BYTES), 10).unwrap();
        assert!(!classic.fits);
        assert_eq!(compact.game_key, classic.game_key);
        assert_eq!(
            compact.public_nodes_upper_bound,
            classic.public_nodes_upper_bound
        );
        assert_eq!(
            compact.combo_action_cells_upper_bound,
            classic.combo_action_cells_upper_bound
        );

        let short = RiverSolve::plan(
            &request(&game, SCHEDULE, compact.estimated_peak_bytes - 1),
            10,
        )
        .unwrap();
        assert_eq!(short.estimated_peak_bytes, compact.estimated_peak_bytes);
        assert!(!short.fits);
    }
}

#[test]
fn compact_construction_enforces_the_exact_plan_budget() {
    let game = representative_game();
    let lanes = if cfg!(feature = "parallel") { 10 } else { 0 };
    let plan = RiverSolve::plan(&request(&game, SCHEDULE, BUDGET_BYTES), lanes).unwrap();
    with_lanes(lanes, || {
        let short = request(&game, SCHEDULE, plan.estimated_peak_bytes - 1);
        let error = RiverSolve::from_json(&short)
            .err()
            .expect("compact construction accepted one byte below its projection");
        assert_eq!(error.code, "memory-budget");

        let exact = request(&game, SCHEDULE, plan.estimated_peak_bytes);
        assert!(RiverSolve::plan(&exact, lanes).unwrap().fits);
        assert_eq!(
            RiverSolve::from_json(&exact).unwrap().game_key(),
            plan.game_key
        );
    });
}

#[test]
fn compact_replay_matches_across_batch_boundaries_and_lanes() {
    let mut game = representative_game();
    // Eight OOP rows activate the parallel chance walk on that seat's update.
    game.ranges[0].extend(
        [[49, 36], [20, 21], [31, 30], [19, 4], [50, 42]].map(|[a, b]| weighted(Combo::new(a, b))),
    );
    let request = request(&game, SCHEDULE, BUDGET_BYTES);
    let baseline = with_lanes(0, || {
        let mut solve = RiverSolve::from_json(&request).unwrap();
        solve.step(5).unwrap();
        let early = solve.check().unwrap();
        assert_eq!(early.iterations, 5);
        solve.step(11).unwrap();
        assert!(solve.snapshot().is_none());
        let snapshot = solve.check().unwrap();
        check_snapshot(&snapshot, &request, 0);
        assert_ne!(snapshot.strategy_key, early.strategy_key);
        snapshot
    });
    assert_eq!(baseline.iterations, 16);

    let replay = |lanes| {
        with_lanes(lanes, || {
            let mut solve = RiverSolve::from_json(&request).unwrap();
            solve.step(16).unwrap();
            let snapshot = solve.check().unwrap();
            check_snapshot(&snapshot, &request, lanes);
            frozen_snapshot(&snapshot)
        })
    };
    let expected = frozen_snapshot(&baseline);
    assert_eq!(replay(0), expected);
    #[cfg(feature = "parallel")]
    assert_eq!(replay(10), expected);
}

#[test]
fn compact_frozen_standard_result_matches_independent_pairwise_responses() {
    let game = representative_game();
    let request = request(&game, SCHEDULE, BUDGET_BYTES);
    with_lanes(0, || {
        let mut solve = RiverSolve::from_json(&request).unwrap();
        solve.step(16).unwrap();
        let mut snapshot = solve.check().unwrap();
        while !snapshot.quality.qualified && solve.iterations() < 256 {
            solve.step((256 - solve.iterations()).min(32)).unwrap();
            snapshot = solve.check().unwrap();
        }
        check_snapshot(&snapshot, &request, 0);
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

fn check_snapshot(snapshot: &Snapshot, request: &str, lanes: usize) {
    let plan = RiverSolve::plan(request, lanes).unwrap();
    assert_eq!(snapshot.algorithm, WIDE_FLOP_COMPACT_ALGORITHM);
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
