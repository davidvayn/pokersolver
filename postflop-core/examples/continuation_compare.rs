//! Native-only pilot; no experimental model is exported or wired to the UI.
#[path = "support/continuation.rs"]
mod continuation;
#[path = "support/fixtures.rs"]
mod fixtures;
#[path = "support/recipe.rs"]
mod recipe;
use continuation::{Family, Method, Options};
use postflop_core::allocation;
use serde_json::json;
use sha2::{Digest, Sha256};
use std::{
    io::{self, Read},
    time::Instant,
};
fn main() {
    let args: Vec<_> = std::env::args().skip(1).collect();
    assert_eq!(
        args.len(),
        2,
        "prepare FIXTURE | solve reconstruction|multi-valued"
    );
    if args[0] == "prepare" || args[0] == "prepare-compact" {
        assert!(
            fixtures::PRIMARY.contains(&args[1].as_str())
                || fixtures::FRESH.contains(&args[1].as_str())
                || args[1] == "turn-8-stream"
                || args[1] == "turn-32-stream"
        );
        let family = fixtures::prepare(&args[1]);
        if args[0] == "prepare-compact" {
            println!(
                "{}",
                serde_json::to_string(&recipe::Recipe::from_family(&family)).unwrap()
            );
        } else {
            println!("{}", serde_json::to_string(&family).unwrap());
        }
        return;
    }
    assert!(args[0] == "solve" || args[0] == "solve-compact");
    let method = match args[1].as_str() {
        "reconstruction" => Method::Reconstruction,
        "multi-valued" => Method::MultiValued,
        _ => panic!("unknown pilot method"),
    };
    let mut input = String::new();
    io::stdin()
        .take(16 * 1024 * 1024 + 1)
        .read_to_string(&mut input)
        .unwrap();
    assert!(input.len() <= 16 * 1024 * 1024);
    let compact = args[0] == "solve-compact";
    let (mut family, recipe, game) = if compact {
        let recipe: recipe::Recipe = serde_json::from_str(&input).unwrap();
        let game = recipe.validate();
        (None, Some(recipe), Some(game))
    } else {
        (
            Some(serde_json::from_str::<Family>(&input).unwrap()),
            None,
            None,
        )
    };
    drop(input);
    if let Some(family) = &mut family {
        assert!(!family.problems.is_empty() && family.problems.len() <= 49);
        for p in &mut family.problems {
            p.validate();
            // Both layouts discard the replaced source policy after auditing;
            // streaming's memory gain must not come from an unfair duplicate.
            p.blueprint = None;
        }
    }
    assert!(
        allocation::stats().enabled,
        "build with --features allocation-tracking"
    );
    let baseline = allocation::stats().live_bytes;
    allocation::reset_peak();
    let start = Instant::now();
    // Only one child optimizer is resident at a time. Immutable prepared input
    // and retained results remain counted in total controlled allocation.
    let results: Vec<_> = if let Some(recipe) = &recipe {
        (0..recipe.children.len())
            .map(|i| {
                let p = recipe.materialize(game.as_ref().unwrap(), i);
                continuation::solve(&p, method, Options::default())
            })
            .collect()
    } else {
        family
            .as_ref()
            .unwrap()
            .problems
            .iter()
            .map(|p| continuation::solve(p, method, Options::default()))
            .collect()
    };
    let solve_ms = start.elapsed().as_secs_f64() * 1000.0;
    let stats = allocation::stats();
    let nash: f64 = results
        .iter()
        .map(|r| r.chance_weight * r.quality.nash_conv_bb)
        .sum();
    let gadget: f64 = results
        .iter()
        .map(|r| r.chance_weight * r.quality.gadget_nash_conv_bb)
        .sum();
    let mut identity = Sha256::new();
    let (id, game_key, source_key, source_nash, prep_ms, prep_peak) = if let Some(r) = &recipe {
        (
            &r.id,
            &r.game_key,
            &r.source_strategy_key,
            r.source_nash_conv_bb,
            r.preparation_ms,
            r.preparation_peak_bytes,
        )
    } else {
        let f = family.as_ref().unwrap();
        (
            &f.id,
            &f.game_key,
            &f.source_strategy_key,
            f.source_nash_conv_bb,
            f.preparation_ms,
            f.preparation_peak_bytes,
        )
    };
    identity.update(game_key.as_bytes());
    identity.update(source_key.as_bytes());
    identity.update(args[1].as_bytes());
    for r in &results {
        identity.update(r.id.as_bytes());
        for b in &r.bet {
            identity.update(b.to_le_bytes());
        }
    }
    println!(
        "{}",
        json!({"schema":"exact-continuation-comparison-v1","fixture":id,"method":method,"compactRecipe":compact,"targets":Options::default(),"gameKey":game_key,"sourceStrategyKey":source_key,"strategyKey":format!("{:x}",identity.finalize()),"qualified":results.iter().all(|r|r.quality.qualified),"nashConvBb":nash,"gadgetNashConvBb":gadget,"sourceNashConvBb":source_nash,"solveMs":solve_ms,"preparedInputResidentBytes":baseline,"totalControlledPeakBytes":stats.peak_bytes,"optimizerPeakAdditionalBytes":stats.peak_bytes.saturating_sub(baseline),"liveAfterSolveBytes":stats.live_bytes,"preparationMs":prep_ms,"preparationPeakBytes":prep_peak,"scope":"native pilot only; complete menu for declared check/all-in game, not general flop speed","results":results})
    );
}
