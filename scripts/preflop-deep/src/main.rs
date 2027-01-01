mod continuation;
mod runouts;
mod solve;

use continuation::{Continuation, LINES};
use runouts::{Chance, Hands, Runouts};
use serde_json::{json, Map, Value};
use solve::{Game, Rows, ACTIONS, ACTION_LABELS, ACTORS, IDS};
use std::collections::BTreeSet;
use std::env;
use std::fs;
use std::io::{BufWriter, Write};
use std::path::PathBuf;
use std::thread;

const TRAIN_SEED: u64 = 20_261_231;
const HOLDOUT_SEED: u64 = 20_270_101;
const CONTINUATION_SEED: u64 = 20_261_230;
const DEFAULT_BOARDS: usize = 32_768;
const DEFAULT_ITERATIONS: usize = 2400;
const DEFAULT_CONTINUATION_DEALS: usize = 3_000_000;
const DEFAULT_PAYOFF_DEALS: usize = 2_048;

const BASELINE: [&str; 2] = [
    include_str!("../../../data/preflop/archive/deep-100-v1.json"),
    include_str!("../../../data/preflop/archive/deep-200-v1.json"),
];

fn action_names(node: usize) -> Vec<&'static str> {
    ACTIONS[node].iter().map(|&a| ACTION_LABELS[a]).collect()
}

struct Experiment {
    boards: usize,
    iterations: usize,
    continuation_deals: usize,
    payoff_deals: usize,
    training: Runouts,
    holdout: Runouts,
    continuation: Vec<Continuation>,
    baseline: [Rows; 2],
}

fn hand_class_rows(hands: &Hands, node: usize, rows: &[[f64; 3]]) -> Map<String, Value> {
    hands
        .labels
        .iter()
        .zip(rows)
        .map(|(label, row)| {
            (
                label.clone(),
                json!(ACTIONS[node].iter().map(|&a| row[a]).collect::<Vec<_>>()),
            )
        })
        .collect()
}

fn baseline(hands: &Hands, index: usize) -> Rows {
    let value: Value = serde_json::from_str(BASELINE[index]).unwrap();
    assert_eq!(value["depthBb"], [100, 200][index]);
    std::array::from_fn(|n| {
        let node = &value["nodes"][IDS[n]];
        assert_eq!(node["actions"], json!(action_names(n)));
        std::array::from_fn(|h| {
            let row = &node["frequencies"][&hands.labels[h]];
            let mut weights = [0.0; 3];
            for (i, &action) in ACTIONS[n].iter().enumerate() {
                weights[action] = row[i].as_f64().unwrap();
            }
            assert!((weights.iter().sum::<f64>() - 1.0).abs() < 1e-10);
            weights
        })
    })
}

fn artifact(index: usize, hands: &Hands, experiment: &Experiment) -> Value {
    let depth = [100, 200][index];
    let train_game = Game::new(depth as f64, hands, &experiment.training);
    let holdout_game = Game::new(depth as f64, hands, &experiment.holdout);
    let mut rows = solve::train(&train_game, experiment.iterations);
    let (_, raw_nash_conv) = train_game.check(&rows);
    let (_, raw_holdout_nash_conv) = holdout_game.check(&rows);
    let (dropped_actions, max_dropped_mass) = solve::prune_roundoff(&mut rows);
    let action_losses = train_game.action_losses(&rows);
    let (ev, nash_conv) = train_game.check(&rows);
    let (holdout_ev, holdout_nash_conv) = holdout_game.check(&rows);
    let (_, baseline_training_gap) = train_game.check(&experiment.baseline[index]);
    let (_, baseline_holdout_gap) = holdout_game.check(&experiment.baseline[index]);
    let stats = solve::summarize(hands, &rows);
    eprintln!(
        "{depth} BB | NashConv {raw_nash_conv:.9} -> {nash_conv:.9} BB/hand | holdout {raw_holdout_nash_conv:.9} -> {holdout_nash_conv:.9} BB/hand | archived policy on matched holdout {baseline_holdout_gap:.9}"
    );
    let nodes: Map<String, Value> = IDS
        .iter()
        .enumerate()
        .map(|(n, &id)| {
            let stat = &stats[n];
            eprintln!(
                "  {id}: reach {:.5}, action shares {:?}, {} mixed classes",
                stat.reach, stat.frequencies, stat.mixed_classes
            );
            let mut node = json!({
                "actor": ACTORS[n],
                "actions": action_names(n),
                "frequencies": hand_class_rows(hands, n, &rows[n]),
                "actionLossBb": hand_class_rows(hands, n, &action_losses[n]),
            });
            if let Some(raise) = train_game.nodes[n].raise_to {
                node["raiseToBb"] = json!(raise);
            }
            (id.to_owned(), node)
        })
        .collect();
    let coverage: Map<String, Value> = IDS
        .iter()
        .zip(stats.iter())
        .enumerate()
        .map(|(n, (&id, stat))| {
            let frequencies: Vec<f64> = ACTIONS[n].iter().map(|&a| stat.frequencies[a]).collect();
            let first_bet = (1..=4)
                .contains(&n)
                .then(|| experiment.continuation[index * 4 + n - 1].first_bet);
            (
                id.to_owned(),
                json!({
                    "reach": stat.reach,
                    "conditionalActionFrequencies": frequencies,
                    "mixedClasses": stat.mixed_classes,
                    "firstFlopBetBbAfterCall": first_bet,
                }),
            )
        })
        .collect();
    json!({
        "schema": "hu-deep-preflop-v1",
        "depthBb": depth,
        "model": {
            "name": "Heads-up preflop DCFR with learned flop, turn and river continuations",
            "method": "Full preflop traversal, alternating DCFR(1.5, 0, 2), own-reach weighted average",
            "continuationId": "street-bucket-mccfr-v2",
            "continuation": "Position and public-history-specific external-sampling MCCFR after each non-all-in call, using blocker-aware made-hand ranks and straight and flush draws. Each street supports one stack-capped geometric bet and one capped raise. All-in calls run to showdown.",
            "rakeBb": 0,
            "iterations": experiment.iterations,
            "continuationTrainingSeed": CONTINUATION_SEED,
            "pilotContinuationDealsPerLine": experiment.continuation_deals / 4,
            "continuationDealsPerLine": experiment.continuation_deals,
            "trainingSeed": TRAIN_SEED,
            "holdoutSeed": HOLDOUT_SEED,
            "boardsPerSample": experiment.boards,
            "compatibleDealsPerClassPairPerSample": experiment.payoff_deals,
            "publicBoardSamplesDisjointUpToSuitAndFlopPermutation": true,
            "inSampleNashConvBbPerHand": nash_conv,
            "holdoutNashConvBbPerHand": holdout_nash_conv,
            "unprunedInSampleNashConvBbPerHand": raw_nash_conv,
            "unprunedHoldoutNashConvBbPerHand": raw_holdout_nash_conv,
            "baseline": {
                "artifact": format!("data/preflop/archive/deep-{depth}-v1.json"),
                "inSampleNashConvBbPerHandUnderNewModel": baseline_training_gap,
                "holdoutNashConvBbPerHandUnderNewModel": baseline_holdout_gap,
            },
            "exportMinimumPositiveProbability": solve::MIN_EXPORT_PROBABILITY,
            "exportDroppedActions": dropped_actions,
            "exportMaximumRemovedProbabilityPerHandClass": max_dropped_mass,
            "inSampleButtonEvBbPerHand": ev,
            "holdoutButtonEvBbPerHand": holdout_ev,
            "scope": "The best-response gaps cover preflop deviations in this raise-only abstraction with frozen learned continuation payoffs. Full-game exploitability and individual frequency error are unmeasured.",
            "coverage": coverage,
        },
        "nodes": nodes,
    })
}

fn train_continuations(
    hands: &Hands,
    chance: &Chance,
    prior: &[Rows; 2],
    update: Option<&[Rows; 2]>,
    deals: usize,
    workers: usize,
) -> Vec<Continuation> {
    let policies = thread::scope(|scope| {
        let pieces = (0..workers.min(LINES))
            .map(|worker| {
                scope.spawn(move || {
                    (worker..LINES)
                        .step_by(workers)
                        .map(|line| {
                            let seat_seed =
                                CONTINUATION_SEED + 2 * line as u64 + u64::from(update.is_some());
                            let policy = Continuation::train(
                                line,
                                hands,
                                chance,
                                &prior[line / 4],
                                update.map(|rows| &rows[line / 4]),
                                deals,
                                seat_seed,
                            );
                            eprintln!(
                                "  trained {} BB continuation after call at {}",
                                [100, 200][line / 4],
                                IDS[line % 4 + 1]
                            );
                            (line, policy)
                        })
                        .collect::<Vec<_>>()
                })
            })
            .collect::<Vec<_>>();
        pieces
            .into_iter()
            .flat_map(|piece| piece.join().unwrap())
            .collect::<Vec<_>>()
    });
    let mut policies = policies;
    policies.sort_unstable_by_key(|(line, _)| *line);
    policies.into_iter().map(|(_, policy)| policy).collect()
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut arguments = env::args().skip(1);
    let output = arguments
        .next()
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("data/preflop"));
    let mut setting = |default| {
        arguments
            .next()
            .map(|value| value.parse::<usize>())
            .transpose()
            .map(|n| n.unwrap_or(default))
    };
    let count = setting(DEFAULT_BOARDS)?;
    let iterations = setting(DEFAULT_ITERATIONS)?;
    let workers = setting(8)?;
    let continuation_deals = setting(DEFAULT_CONTINUATION_DEALS)?;
    let payoff_deals = setting(DEFAULT_PAYOFF_DEALS)?;
    if !(128..=65_536).contains(&count)
        || iterations == 0
        || !(1..=8).contains(&workers)
        || continuation_deals < 4
        || payoff_deals < 4
        || arguments.next().is_some()
    {
        return Err("usage: generate-deep-preflop [output_dir] [128..65536 boards] [preflop iterations] [1..8 workers] [continuation deals per line] [payoff deals per class pair]".into());
    }
    let hands = Hands::new();
    let baseline = std::array::from_fn(|index| baseline(&hands, index));
    let mut used = BTreeSet::new();
    let training_boards = runouts::sample_boards(count, TRAIN_SEED, &mut used);
    let holdout_boards = runouts::sample_boards(count, HOLDOUT_SEED, &mut used);
    eprintln!("Building features from {count} training boards");
    let training_chance = Chance::new(&hands, &training_boards, workers);
    eprintln!("Training pilot continuations");
    let pilot = train_continuations(
        &hands,
        &training_chance,
        &baseline,
        None,
        continuation_deals / 4,
        workers,
    );
    eprintln!("Estimating pilot continuation payoffs");
    let pilot_payoffs = Runouts::new(
        &hands,
        &training_chance,
        &pilot,
        (payoff_deals / 4).max(4),
        TRAIN_SEED + 1,
        workers,
    );
    let updated = std::array::from_fn(|index| {
        let game = Game::new([100.0, 200.0][index], &hands, &pilot_payoffs);
        solve::train(&game, (iterations / 2).max(1))
    });
    eprintln!("Training final continuations using updated ranges");
    let continuation = train_continuations(
        &hands,
        &training_chance,
        &baseline,
        Some(&updated),
        continuation_deals,
        workers,
    );
    eprintln!("Estimating final training payoffs");
    let training = Runouts::new(
        &hands,
        &training_chance,
        &continuation,
        payoff_deals,
        TRAIN_SEED + 2,
        workers,
    );
    drop(training_chance);
    eprintln!("Building held-out features from {count} disjoint boards");
    let holdout_chance = Chance::new(&hands, &holdout_boards, workers);
    eprintln!("Estimating holdout payoffs with frozen continuation strategies");
    let holdout = Runouts::new(
        &hands,
        &holdout_chance,
        &continuation,
        payoff_deals,
        HOLDOUT_SEED + 2,
        workers,
    );
    let experiment = Experiment {
        boards: count,
        iterations,
        continuation_deals,
        payoff_deals,
        training,
        holdout,
        continuation,
        baseline,
    };
    fs::create_dir_all(&output)?;
    for (index, depth) in [100, 200].into_iter().enumerate() {
        let data = artifact(index, &hands, &experiment);
        let filename = output.join(format!("deep-{depth}.json"));
        let mut file = BufWriter::new(fs::File::create(filename)?);
        serde_json::to_writer_pretty(&mut file, &data)?;
        writeln!(file)?;
        file.flush()?;
    }
    Ok(())
}
