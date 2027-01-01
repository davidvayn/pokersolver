#[allow(dead_code)]
#[path = "../examples/support/menu_response.rs"]
mod menu_response;

use menu_response::{evaluate_policy, Node, OffTree};
use postflop_core::{
    cards::{all_combos, Combo},
    game::ComboWeight,
    payoff::PayoffRules,
    river::{RiverSolve, Snapshot},
    rules::{BettingRules, Phase, Size, StreetGrid},
    GameSpec,
};
use serde_json::json;

const STANDARD: f64 = 0.005;
const BUDGET: u64 = 768 * 1024 * 1024;
const COMPACT: &str = "wide-flop-selective";
const CYCLE: &str = "wide-flop-cycle";
const LEARNED: &str = "wide-flop-learned";
const LEARNED_ALGORITHM: &str = "exact-flop-turn-river-weighted-dcfr-learned-v1";
const CONDITIONED: &str = "wide-flop-conditioned";
const CONDITIONED_ALGORITHM: &str = "exact-flop-turn-river-weighted-dcfr-conditioned-v1";

fn expanded_game() -> GameSpec {
    let to = |chips| Size::To { chips };
    let ranges = [
        [
            [48, 12],
            [46, 42],
            [48, 50],
            [4, 7],
            [22, 38],
            [24, 17],
            [37, 2],
            [28, 40],
        ],
        [
            [46, 45],
            [42, 38],
            [49, 51],
            [46, 48],
            [6, 11],
            [19, 25],
            [34, 27],
            [50, 30],
        ],
    ];
    GameSpec {
        schema_version: 1,
        units_per_bb: 1000,
        board: vec![0, 5, 10],
        pot_before_street: 3001,
        stacks: [6500, 3500],
        street_bets: [0, 1500],
        to_act: 0,
        acted: [false, true],
        last_full_raise: 1500,
        raises: 0,
        ranges: ranges.map(|hands| {
            hands
                .into_iter()
                .enumerate()
                .map(|(i, [a, b])| ComboWeight {
                    combo_key: Combo::new(a, b).key() as u16,
                    weight: (i % 5 + 1) as f64 / 4.0,
                })
                .collect()
        }),
        betting: BettingRules {
            min_bet: 1000,
            max_raises: Some(2),
            include_all_in: false,
            streets: [
                StreetGrid {
                    bets: [vec![], vec![]],
                    raises: [vec![to(3500)], vec![to(5001)]],
                },
                StreetGrid {
                    bets: [vec![], vec![]],
                    raises: [vec![], vec![]],
                },
                StreetGrid {
                    bets: [vec![to(1000)], vec![]],
                    raises: [vec![], vec![to(3500)]],
                },
            ],
        },
        payoff: PayoffRules::RakeFree,
    }
}

fn request(game: &GameSpec, schedule: &str) -> String {
    json!({
        "game": game,
        "trainingSchedule": schedule,
        "options": { "targetPotFraction": STANDARD, "memoryBudgetBytes": BUDGET },
    })
    .to_string()
}

#[cfg(all(feature = "fit-policy", not(target_arch = "wasm32")))]
#[test]
fn resuming_a_qualified_teacher_produces_identical_model_and_fitting_state() {
    use postflop_core::river::{fit_conditioned_policy, fit_policy};

    let mut teacher: serde_json::Value =
        serde_json::from_str(&request(&expanded_game(), CYCLE)).unwrap();
    teacher["iterations"] = json!(64);
    let mut retry = teacher.clone();
    // Eight updates miss the gate. Retry without incorporating those rows.
    retry["iterations"] = json!(8);
    retry["maxIterations"] = json!(64);
    for (conditioned, model_magic, state_magic) in
        [(false, b"LP01", b"LS01"), (true, b"CP01", b"CS01")]
    {
        let fit = |jobs: serde_json::Value, initial: Option<&[u8]>| {
            let mut checkpoints = Vec::new();
            let checkpoint = |model: &[u8], state: &[u8]| {
                checkpoints.push((model.to_vec(), state.to_vec()));
                Ok(())
            };
            let input = jobs.to_string();
            if conditioned {
                fit_conditioned_policy(&input, initial, checkpoint)
            } else {
                fit_policy(&input, initial, checkpoint)
            }
            .unwrap();
            checkpoints
        };
        let batch = fit(json!([teacher, retry]), None);
        assert_eq!(batch.len(), 2);
        assert!(batch[0].0.starts_with(model_magic));
        assert!(batch[0].1.starts_with(state_magic));
        assert!(batch[0].1 != batch[1].1);
        let resumed = fit(json!([teacher]), Some(&batch[0].1));
        assert_eq!(resumed.len(), 1);
        assert!(resumed[0] == batch[1]);
    }
}

#[cfg(all(feature = "fit-policy", not(target_arch = "wasm32")))]
#[test]
fn conditioned_fitter_rejects_learned_teachers() {
    use postflop_core::river::fit_conditioned_policy;

    for schedule in [LEARNED, CONDITIONED] {
        let mut teacher: serde_json::Value =
            serde_json::from_str(&request(&expanded_game(), schedule)).unwrap();
        teacher["iterations"] = json!(64);
        let error = fit_conditioned_policy(&json!([teacher]).to_string(), None, |_, _| {
            panic!("learned teachers cannot publish a conditioned model")
        })
        .unwrap_err();
        assert_eq!(error.code, "teacher");
        assert!(error.message.contains("cold"));
    }
}

#[test]
fn full_flop_ranges_and_raises_fit_the_compact_plan() {
    let mut game = expanded_game();
    let full_range: Vec<_> = all_combos()
        .into_iter()
        .filter(|hand| hand.cards().iter().all(|card| !game.board.contains(card)))
        .map(|hand| ComboWeight {
            combo_key: hand.key() as u16,
            weight: 1.0,
        })
        .collect();
    game.ranges = [full_range.clone(), full_range];

    let compact = RiverSolve::plan(&request(&game, COMPACT), 10).unwrap();
    let cycle = RiverSolve::plan(&request(&game, CYCLE), 10).unwrap();
    let classic = RiverSolve::plan(&request(&game, "classic"), 10).unwrap();
    assert!(compact.fits);
    assert!(cycle.fits);
    assert_eq!(cycle.game_key, compact.game_key);
    assert_eq!(cycle.maximum_private_rows, 1176);
    assert_eq!(
        cycle.combo_action_cells_upper_bound,
        compact.combo_action_cells_upper_bound
    );
    assert!(!classic.fits);
    assert_eq!(compact.maximum_private_rows, 1176);
    assert_eq!(compact.game_key, classic.game_key);
    assert_eq!(
        compact.combo_action_cells_upper_bound,
        classic.combo_action_cells_upper_bound
    );

    game.betting.max_raises = Some(0);
    let capped = RiverSolve::plan(&request(&game, COMPACT), 10).unwrap();
    assert_ne!(compact.game_key, capped.game_key);
    assert!(compact.public_nodes_upper_bound > capped.public_nodes_upper_bound);
}

#[test]
fn cold_expanded_policy_matches_pairwise_best_responses_with_short_all_in_raises() {
    verify_expanded_policy(COMPACT);
}

#[test]
fn cycle_policy_matches_pairwise_best_responses_with_short_all_in_raises() {
    verify_expanded_policy(CYCLE);
}

#[test]
fn active_policy_matches_pairwise_best_responses_with_short_all_in_raises() {
    verify_expanded_policy("wide-flop-active");
}

#[test]
fn learned_packed_policy_matches_pairwise_best_responses_on_the_expanded_tree() {
    verify_seeded_expanded_policy(LEARNED, LEARNED_ALGORITHM);
}

#[test]
fn conditioned_packed_policy_matches_pairwise_best_responses_on_the_expanded_tree() {
    verify_seeded_expanded_policy(CONDITIONED, CONDITIONED_ALGORITHM);
}

fn verify_seeded_expanded_policy(schedule: &str, algorithm: &str) {
    verify_expanded_policy_with(schedule, |solve| {
        const CHECK_INTERVAL: u32 = 32;
        const MAX_UPDATES: u32 = 512;
        loop {
            solve.step(CHECK_INTERVAL).unwrap();
            let snapshot = solve.check().unwrap();
            assert_eq!(snapshot.algorithm, algorithm);
            assert_eq!(
                snapshot.layout,
                "shared-betting-geometry-distinct-history-i16-u16-v1"
            );
            if snapshot.quality.qualified || snapshot.iterations == MAX_UPDATES {
                break snapshot;
            }
        }
    });
}

fn verify_expanded_policy(schedule: &str) {
    verify_expanded_policy_with(schedule, |solve| {
        solve.step(8).unwrap();
        assert!(!solve.check().unwrap().quality.qualified);
        solve.step(56).unwrap();
        solve.check().unwrap()
    });
}

fn verify_expanded_policy_with(schedule: &str, train: impl Fn(&mut RiverSolve) -> Snapshot + Sync) {
    let game = expanded_game();
    let encoded = request(&game, schedule);
    let run = || {
        let mut solve = RiverSolve::from_json(&encoded).unwrap();
        let snapshot = train(&mut solve);
        assert!(snapshot.quality.qualified, "{:?}", snapshot.quality);
        assert_eq!(snapshot.quality.requested_pot_fraction, STANDARD);
        (solve, snapshot)
    };
    #[cfg(feature = "parallel")]
    let pool = |threads| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
    };
    #[cfg(feature = "parallel")]
    let (mut solve, snapshot) = pool(1).install(run);
    #[cfg(not(feature = "parallel"))]
    let (mut solve, snapshot) = run();

    #[cfg(feature = "parallel")]
    {
        let replay = pool(3).install(|| {
            let mut solve = RiverSolve::from_json(&encoded).unwrap();
            solve.step(1).unwrap();
            while solve.iterations() < snapshot.iterations {
                solve
                    .step((snapshot.iterations - solve.iterations()).min(64))
                    .unwrap();
            }
            solve.check().unwrap()
        });
        assert_eq!(snapshot.game_key, replay.game_key);
        assert_eq!(snapshot.strategy_key, replay.strategy_key);
        assert_eq!(json!(snapshot.quality), json!(replay.quality));
    }

    let game = game.validate().unwrap();
    assert_eq!(snapshot.game_key, game.key);
    assert!(snapshot.warm_start.is_none());
    solve.finish_training().unwrap();
    let dump = solve.policy_dump().unwrap();
    assert_eq!(dump["snapshot"]["strategyKey"], snapshot.strategy_key);
    let policy = Node::import(&game, serde_json::from_value(dump).unwrap()).unwrap();
    let oracle = evaluate_policy(&game, &policy, &policy, OffTree::LargerControl)
        .unwrap()
        .expanded;
    assert!(oracle.standard_pass);
    let close = |actual: f64, expected: f64| {
        assert!((actual - expected).abs() < 1e-10, "{actual} != {expected}");
    };
    for seat in 0..2 {
        close(
            snapshot.quality.profile_value_bb[seat],
            oracle.profile_value_bb[seat],
        );
        close(
            snapshot.quality.best_response_value_bb[seat],
            oracle.best_response_value_bb[seat],
        );
        close(
            snapshot.quality.response_gain_bb[seat],
            oracle.response_gain_bb[seat],
        );
    }
    close(snapshot.quality.nash_conv_bb, oracle.nash_conv_bb);

    let view = |path: &[&str]| {
        let path: Vec<_> = path.iter().map(|event| (*event).to_owned()).collect();
        let view = solve.view(&snapshot.strategy_key, &path).unwrap();
        assert_eq!(view.game_key, snapshot.game_key);
        assert_eq!(view.strategy_key, snapshot.strategy_key);
        view
    };
    let facing_short_raise = view(&["wager:3500", "wager:5000"]);
    assert_eq!(facing_short_raise.state.stacks, [3000, 0]);
    assert_eq!(facing_short_raise.state.last_full_raise, 2000);
    assert!(facing_short_raise
        .actions
        .iter()
        .map(|a| a.id.as_str())
        .eq(["fold", "call"]));
    let runout = view(&["wager:3500", "wager:5000", "call", "card:3", "card:8"]);
    assert_eq!(runout.state.phase, Phase::Showdown);
    assert!(runout.actions.is_empty());

    let river = view(&[
        "wager:3500",
        "call",
        "card:3",
        "check",
        "check",
        "card:8",
        "wager:1000",
    ]);
    assert!(river.actions[2].all_in);
    assert_eq!(river.actions[2].id, "wager:1500");
}

#[test]
#[cfg(feature = "parallel")]
fn cycle_dispatches_nine_histories_without_changing_card_or_lane_reductions() {
    // Check through, bet/call or bet/raise/call for two sizes from each
    // position. Every history has all 49 public turns and all legal rivers.
    let mut game = expanded_game();
    game.pot_before_street = 5000;
    game.stacks = [97500; 2];
    game.street_bets = [0; 2];
    game.acted = [false; 2];
    game.last_full_raise = 1000;
    game.betting.max_raises = Some(1);
    let pot = |basis_points| Size::Pot { basis_points };
    let jam = Size::To { chips: 97500 };
    game.betting.streets[0] = StreetGrid {
        bets: std::array::from_fn(|_| vec![pot(3300), pot(15000), jam.clone()]),
        raises: std::array::from_fn(|_| vec![pot(5000), jam.clone()]),
    };
    game.betting.streets[2] = StreetGrid {
        bets: std::array::from_fn(|_| vec![pot(7500), jam.clone()]),
        raises: [vec![], vec![]],
    };
    let encoded = request(&game, CYCLE);
    let calculate = |threads, split| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(|| {
                let mut solve = RiverSolve::from_json(&encoded).unwrap();
                if split {
                    solve.step(1).unwrap();
                    solve.step(2).unwrap();
                } else {
                    solve.step(3).unwrap();
                }
                solve.check().unwrap()
            })
    };
    let serial = calculate(1, false);
    let parallel = calculate(3, true);
    assert_eq!(serial.game_key, parallel.game_key);
    assert_eq!(serial.strategy_key, parallel.strategy_key);
    assert_eq!(json!(serial.quality), json!(parallel.quality));
}
