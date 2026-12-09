//! Explicit pilot games, not substitutions for the frozen 24-case workload.
use super::continuation::{Family, Policy, Problem, RetainedPolicy};
use postflop_core::{
    allocation,
    cards::{all_combos, Combo},
    game::{ComboWeight, ValidatedGame},
    payoff,
    river::{RiverSolve, SolveOptions},
    rules::{Phase, Size},
    GameSpec,
};
use serde_json::Value;
use std::time::Instant;

pub const PRIMARY: &[&str] = &["river-dry", "river-trips", "river-king", "river-ace"];
pub const FRESH: &[&str] = &[
    "fresh-8-dry",
    "fresh-8-monotone",
    "fresh-16-connected",
    "fresh-16-paired",
];
fn mix(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e3779b97f4a7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d049bb133111eb);
    x ^ (x >> 31)
}
pub fn specification(id: &str) -> GameSpec {
    let fixture: Value =
        serde_json::from_str(include_str!("../../../data/postflop/reference-v1.json")).unwrap();
    let mut spec: GameSpec =
        serde_json::from_value(fixture["fixtures"][0]["game"].clone()).unwrap();
    let (board, rows, pot, stack, seed) = match id {
        "river-dry" => (vec![0, 5, 10, 23, 28], 2, 2000, 2000, 0),
        "river-trips" => (vec![0, 5, 10, 23, 26], 2, 2000, 2000, 0),
        "river-king" => (vec![0, 5, 10, 23, 44], 2, 2000, 2000, 0),
        "river-ace" => (vec![0, 5, 10, 23, 48], 2, 2000, 2000, 0),
        "fresh-8-dry" => (vec![0, 5, 10, 23, 28], 8, 4000, 20000, 701),
        "fresh-8-monotone" => (vec![2, 18, 30, 38, 42], 8, 10000, 50000, 702),
        "fresh-16-connected" => (vec![12, 17, 22, 27, 40], 16, 30000, 100000, 703),
        "fresh-16-paired" => (vec![32, 33, 14, 23, 40], 16, 10000, 50000, 704),
        "turn-8-stream" => (vec![0, 5, 10, 23], 8, 4000, 20000, 705),
        "turn-32-stream" => (vec![0, 5, 10, 23], 32, 4000, 20000, 706),
        _ => panic!("unknown explicit comparison fixture"),
    };
    spec.board = board;
    spec.pot_before_street = pot;
    spec.stacks = [stack, stack];
    spec.units_per_bb = 1000;
    spec.street_bets = [0, 0];
    spec.to_act = 0;
    spec.acted = [false, false];
    spec.raises = 0;
    spec.last_full_raise = 1000;
    let anchors = [
        [Combo::new(51, 50), Combo::new(24, 25)],
        [Combo::new(51, 47), Combo::new(46, 45)],
    ];
    spec.ranges = std::array::from_fn(|p| {
        let mut chosen = anchors[p].to_vec();
        let mut rest: Vec<_> = all_combos()
            .into_iter()
            .filter(|c| !c.cards().iter().any(|c| spec.board.contains(c)) && !chosen.contains(c))
            .collect();
        rest.sort_by_key(|c| mix(c.key() as u64 + seed + 1009 * p as u64));
        chosen.extend(rest.into_iter().take(rows - 2));
        chosen
            .into_iter()
            .enumerate()
            .map(|(i, c)| ComboWeight {
                combo_key: c.key() as u16,
                weight: if rows == 2 {
                    [[0.6, 0.4], [0.55, 0.45]][p][i]
                } else {
                    (1 + mix(c.key() as u64 + seed + p as u64) % 13) as f64 / 13.0
                },
            })
            .collect()
    });
    spec.betting.max_raises = Some(0);
    spec.betting.include_all_in = spec.board.len() == 5;
    for street in &mut spec.betting.streets {
        street.bets = [vec![], vec![]];
        street.raises = [vec![], vec![]];
    }
    if spec.board.len() == 4 {
        spec.betting.streets[2].bets = [
            vec![Size::To { chips: stack }],
            vec![Size::To { chips: stack }],
        ];
    }
    spec
}
fn child(dump: &Value, id: usize, action: &str) -> usize {
    let node = &dump["nodes"][id];
    let index = node["actions"]
        .as_array()
        .unwrap()
        .iter()
        .position(|a| a["id"] == action)
        .expect("fixture action must exist");
    node["children"][index].as_u64().unwrap() as usize
}
fn probabilities(
    dump: &Value,
    id: usize,
    game: &ValidatedGame,
    p: usize,
    action: &str,
) -> Vec<f64> {
    let node = &dump["nodes"][id];
    let index = node["actions"]
        .as_array()
        .unwrap()
        .iter()
        .position(|a| a["id"] == action)
        .unwrap();
    game.spec.ranges[p]
        .iter()
        .map(|h| {
            node["rows"]
                .as_array()
                .unwrap()
                .iter()
                .find(|r| r["comboKey"].as_u64() == Some(h.combo_key as u64))
                .unwrap()["probabilities"][index]
                .as_f64()
                .unwrap()
        })
        .collect()
}
fn problem(id: &str, game: &ValidatedGame, dump: &Value, root: usize, strategy: &str) -> Problem {
    let node = &dump["nodes"][root];
    let board: Vec<u8> = serde_json::from_value(node["state"]["board"].clone()).unwrap();
    let wager = format!("wager:{}", game.spec.stacks[0]);
    let check_node = child(dump, root, "check");
    let wager_node = child(dump, root, &wager);
    let facing = child(dump, check_node, &wager);
    let source = Policy {
        check: probabilities(dump, root, game, 0, "check"),
        call: probabilities(dump, facing, game, 0, "call"),
        bet: probabilities(dump, check_node, game, 1, &wager),
        facing_call: probabilities(dump, wager_node, game, 1, "call"),
    };
    let retained = RetainedPolicy {
        check: source.check.clone(),
        call: source.call.clone(),
        facing_call: source.facing_call.clone(),
    };
    let mut p = materialize(id, game, board, strategy, retained);
    p.take_value = p
        .counterfactual(&source.bet)
        .iter()
        .zip(&p.row_mass)
        .map(|(v, m)| if *m > 0.0 { v / m } else { 0.0 })
        .collect();
    p.baseline_nash_conv_bb = p.full_values(&source).1;
    p.blueprint = Some(source);
    p.validate();
    p
}
pub fn materialize(
    id: &str,
    game: &ValidatedGame,
    board: Vec<u8>,
    strategy: &str,
    retained: RetainedPolicy,
) -> Problem {
    let mut state = game.root();
    if game.spec.board.len() == 4 {
        state = state
            .play("check", &game.spec.betting)
            .unwrap()
            .play("check", &game.spec.betting)
            .unwrap()
            .deal(board[4], &game.spec.betting)
            .unwrap();
    }
    assert_eq!(state.phase, Phase::Decision);
    assert_eq!(state.board, board);
    let all = all_combos();
    let rows = game.spec.ranges[0].len();
    let cols = game.spec.ranges[1].len();
    let mut joint = vec![0.0; rows * cols];
    let mut mass = 0.0;
    for i in 0..rows {
        for j in 0..cols {
            let a = all[game.spec.ranges[0][i].combo_key as usize];
            let b = all[game.spec.ranges[1][j].combo_key as usize];
            if !a.overlaps(b)
                && !a
                    .cards()
                    .iter()
                    .chain(b.cards().iter())
                    .any(|c| board.contains(c))
            {
                let w = game.spec.ranges[0][i].weight * game.spec.ranges[1][j].weight;
                joint[i * cols + j] = w;
                mass += w;
            }
        }
    }
    assert!(mass > 0.0);
    for w in &mut joint {
        *w /= mass;
    }
    let wager = format!("wager:{}", game.spec.stacks[0]);
    let ids = |s: &postflop_core::rules::State| {
        s.actions(&game.spec.betting)
            .into_iter()
            .map(|a| a.id)
            .collect::<Vec<_>>()
    };
    assert_eq!(
        ids(&state),
        vec!["check".to_string(), wager.clone()],
        "pilot must not omit configured root actions"
    );
    let checked = state.play("check", &game.spec.betting).unwrap();
    assert_eq!(ids(&checked), vec!["check".to_string(), wager.clone()]);
    for facing in [
        state.play(&wager, &game.spec.betting).unwrap(),
        checked.play(&wager, &game.spec.betting).unwrap(),
    ] {
        assert_eq!(ids(&facing), vec!["fold".to_string(), "call".to_string()]);
    }
    // Reconstruct one board's exact strength kernel, not one evaluator call
    // for every private pair. Payout depends only on loss/tie/win and public
    // accounting; keep the pure settlement seam as the source of those values.
    let ranks: [Vec<u32>; 2] = std::array::from_fn(|p| {
        game.spec.ranges[p]
            .iter()
            .map(|r| {
                let c = all[r.combo_key as usize];
                if c.cards().iter().any(|c| board.contains(c)) {
                    0
                } else {
                    let mut cards = board.clone();
                    cards.extend(c.cards());
                    postflop_core::evaluator::evaluate(&cards)
                }
            })
            .collect()
    });
    let terminal = |line: &[&str]| {
        let mut s = state.clone();
        for a in line {
            s = s.play(a, &game.spec.betting).unwrap();
        }
        assert_eq!(s.phase, Phase::Showdown);
        let mut payoffs = [None; 3];
        (0..rows * cols)
            .map(|k| {
                if joint[k] == 0.0 {
                    0.0
                } else {
                    let a = all[game.spec.ranges[0][k / cols].combo_key as usize];
                    let b = all[game.spec.ranges[1][k % cols].combo_key as usize];
                    let outcome = match ranks[0][k / cols].cmp(&ranks[1][k % cols]) {
                        std::cmp::Ordering::Less => 0,
                        std::cmp::Ordering::Equal => 1,
                        std::cmp::Ordering::Greater => 2,
                    };
                    *payoffs[outcome].get_or_insert_with(|| {
                        payoff::settle(game, &s, Some([a.cards(), b.cards()]))
                            .unwrap()
                            .unwrap()
                            .net_chips[0] as f64
                            / game.spec.units_per_bb as f64
                    })
                }
            })
            .collect::<Vec<_>>()
    };
    let check_value = terminal(&["check", "check"]);
    let called_value = terminal(&[&wager, "call"]);
    assert_eq!(called_value, terminal(&["check", &wager, "call"]));
    let row_mass = (0..rows)
        .map(|i| joint[i * cols..(i + 1) * cols].iter().sum())
        .collect();
    Problem {
        id: format!("{id}/{}", board[4]),
        game_key: game.key.clone(),
        source_strategy_key: strategy.into(),
        board,
        pot_bb: game.starting_pot() as f64 / game.spec.units_per_bb as f64,
        rows,
        cols,
        joint,
        check_value,
        called_value,
        row_mass,
        take_value: vec![0.0; rows],
        blueprint: None,
        retained,
        baseline_nash_conv_bb: 0.0,
        chance_weight: if game.spec.board.len() == 4 {
            mass / (44.0 * game.compatible_mass)
        } else {
            1.0
        },
    }
}
pub fn prepare(id: &str) -> Family {
    allocation::reset_peak();
    let start = Instant::now();
    let spec = specification(id);
    let game = spec.clone().validate().unwrap();
    let mut solver = RiverSolve::new(
        spec,
        SolveOptions {
            target_pot_fraction: 0.0005,
            memory_budget_bytes: 2_000_000_000,
        },
    )
    .unwrap();
    let checked = (0..1024)
        .find_map(|_| {
            solver.step(64).unwrap();
            let s = solver.check().unwrap();
            s.quality.qualified.then_some(s)
        })
        .expect("common exact teacher did not qualify within explicit pilot budget");
    let dump = solver.policy_dump().unwrap();
    assert_eq!(game.key, checked.game_key);
    assert_eq!(dump["game"], serde_json::to_value(&game.spec).unwrap());
    let problems = if game.spec.board.len() == 5 {
        vec![problem(id, &game, &dump, 0, &checked.strategy_key)]
    } else {
        let chance = child(&dump, child(&dump, 0, "check"), "check");
        dump["nodes"][chance]["children"]
            .as_array()
            .unwrap()
            .iter()
            .map(|n| {
                problem(
                    id,
                    &game,
                    &dump,
                    n.as_u64().unwrap() as usize,
                    &checked.strategy_key,
                )
            })
            .collect()
    };
    assert!(
        (problems
            .iter()
            .map(|p: &Problem| p.chance_weight)
            .sum::<f64>()
            - 1.0)
            .abs()
            < 1e-12
    );
    let baseline: f64 = problems
        .iter()
        .map(|p| p.chance_weight * p.baseline_nash_conv_bb)
        .sum();
    assert!(
        (baseline - checked.quality.nash_conv_bb).abs() < 1e-8,
        "independent pairwise whole-game BR must match the source solver"
    );
    Family {
        id: id.into(),
        game_key: game.key,
        source_strategy_key: checked.strategy_key,
        source_nash_conv_bb: checked.quality.nash_conv_bb,
        preparation_ms: start.elapsed().as_secs_f64() * 1000.0,
        preparation_peak_bytes: allocation::stats().peak_bytes,
        problems,
    }
}
