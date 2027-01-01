mod runouts;
mod solve;

use runouts::{Hands, Runouts};
use serde_json::{json, Map, Value};
use solve::{Game, ACTIONS, ACTION_LABELS, ACTORS, IDS};
use std::env;
use std::fs;
use std::io::{BufWriter, Write};
use std::path::PathBuf;

const TRAIN_SEED: u64 = 20_261_213;
const HOLDOUT_SEED: u64 = 20_261_214;
const DEFAULT_BOARDS: usize = 32768;
const DEFAULT_ITERATIONS: usize = 1600;

fn action_names(node: usize) -> Vec<&'static str> {
    ACTIONS[node].iter().map(|&a| ACTION_LABELS[a]).collect()
}

struct Experiment {
    boards: usize,
    iterations: usize,
    training: Runouts,
    holdout: Runouts,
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

fn artifact(depth: usize, hands: &Hands, experiment: &Experiment) -> Value {
    let train_game = Game::new(depth as f64, hands, &experiment.training);
    let holdout_game = Game::new(depth as f64, hands, &experiment.holdout);
    let mut rows = solve::train(&train_game, experiment.iterations);
    let (_, raw_nash_conv) = train_game.check(&rows);
    let (_, raw_holdout_nash_conv) = holdout_game.check(&rows);
    let (dropped_actions, max_dropped_mass) = solve::prune_roundoff(&mut rows);
    let action_losses = train_game.action_losses(&rows);
    let (ev, nash_conv) = train_game.check(&rows);
    let (holdout_ev, holdout_nash_conv) = holdout_game.check(&rows);
    let stats = solve::summarize(hands, &rows);
    eprintln!(
        "{depth} BB | NashConv {raw_nash_conv:.9} -> {nash_conv:.9} BB/hand | holdout {raw_holdout_nash_conv:.9} -> {holdout_nash_conv:.9} BB/hand"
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
            (
                id.to_owned(),
                json!({
                    "reach": stat.reach,
                    "conditionalActionFrequencies": frequencies,
                    "mixedClasses": stat.mixed_classes,
                    "fixedRiverBetBbAfterCall": train_game.nodes[n].river_bet,
                }),
            )
        })
        .collect();
    json!({
        "schema": "hu-deep-preflop-v1",
        "depthBb": depth,
        "model": {
            "name": "Heads-up preflop DCFR with a fixed river continuation",
            "method": "Full traversal, alternating DCFR(1.5, 0, 2), own-reach weighted average",
            "continuation": "Check down to river, then a fixed position-specific, board-strength-based betting round with one capped bet size. All-in calls run to showdown.",
            "rakeBb": 0,
            "iterations": experiment.iterations,
            "trainingSeed": TRAIN_SEED,
            "holdoutSeed": HOLDOUT_SEED,
            "boardsPerSample": experiment.boards,
            "trainingMinimumCompatibleObservationsPerClassPair": experiment.training.minimum_class_pair_observations,
            "holdoutMinimumCompatibleObservationsPerClassPair": experiment.holdout.minimum_class_pair_observations,
            "inSampleNashConvBbPerHand": nash_conv,
            "holdoutNashConvBbPerHand": holdout_nash_conv,
            "unprunedInSampleNashConvBbPerHand": raw_nash_conv,
            "unprunedHoldoutNashConvBbPerHand": raw_holdout_nash_conv,
            "exportMinimumPositiveProbability": solve::MIN_EXPORT_PROBABILITY,
            "exportDroppedActions": dropped_actions,
            "exportMaximumRemovedProbabilityPerHandClass": max_dropped_mass,
            "inSampleButtonEvBbPerHand": ev,
            "holdoutButtonEvBbPerHand": holdout_ev,
            "scope": "The best-response gaps cover preflop deviations in this raise-only abstraction with frozen continuation payoffs. Full-game exploitability is unmeasured.",
            "coverage": coverage,
        },
        "nodes": nodes,
    })
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut arguments = env::args().skip(1);
    let output = arguments
        .next()
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("data/preflop"));
    let count = arguments
        .next()
        .map(|v| v.parse())
        .transpose()?
        .unwrap_or(DEFAULT_BOARDS);
    let iterations = arguments
        .next()
        .map(|v| v.parse())
        .transpose()?
        .unwrap_or(DEFAULT_ITERATIONS);
    let workers = arguments
        .next()
        .map(|v| v.parse())
        .transpose()?
        .unwrap_or(4);
    if !(32..=32_768).contains(&count)
        || iterations == 0
        || !(1..=8).contains(&workers)
        || arguments.next().is_some()
    {
        return Err("usage: generate-deep-preflop [output_dir] [32..32768 boards] [iterations] [1..8 workers]".into());
    }

    let hands = Hands::new();
    eprintln!("Building training continuation from {count} seeded boards");
    let training = Runouts::new(&hands, count, TRAIN_SEED, workers);
    eprintln!("Building holdout continuation from {count} seeded boards");
    let holdout = Runouts::new(&hands, count, HOLDOUT_SEED, workers);
    let experiment = Experiment {
        boards: count,
        iterations,
        training,
        holdout,
    };
    fs::create_dir_all(&output)?;
    for depth in [100, 200] {
        let data = artifact(depth, &hands, &experiment);
        let filename = output.join(format!("deep-{depth}.json"));
        let mut file = BufWriter::new(fs::File::create(filename)?);
        serde_json::to_writer_pretty(&mut file, &data)?;
        writeln!(file)?;
        file.flush()?;
    }
    Ok(())
}
