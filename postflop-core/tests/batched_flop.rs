use postflop_core::river::RiverSolve;
use serde_json::{json, Value};

#[test]
#[ignore = "replays the old and seeded production policies on the full 128-hand flop"]
fn batched_flop_reproduces_the_recorded_qualified_policy() {
    #[cfg(feature = "parallel")]
    rayon::ThreadPoolBuilder::new()
        .num_threads(9)
        .build()
        .unwrap()
        .install(|| replay_production_flop(10));

    #[cfg(not(feature = "parallel"))]
    replay_production_flop(0);
}

fn replay_production_flop(lanes: usize) {
    let fixtures: Value = serde_json::from_str(include_str!(
        "../../data/postflop/dcfr-wide-2026-12-19.json"
    ))
    .unwrap();
    let production: Value = serde_json::from_str(include_str!(
        "../../data/postflop/dcfr-training-cost-2026-12-23.json"
    ))
    .unwrap();
    let baseline = &production["production"]["128"]["baseline"];
    let seeded: Value = serde_json::from_str(include_str!(
        "../../data/postflop/dcfr-seeded-2026-12-26.json"
    ))
    .unwrap();
    let current = &seeded["production"]["128"];
    let budget = baseline["memoryBudgetBytes"].as_u64().unwrap();
    assert_eq!(current["memoryBudgetBytes"], budget);
    assert!(
        current["snapshots"]["seeded"]["iterations"]
            .as_u64()
            .unwrap()
            <= 164
    );
    for (schedule, snapshot) in [
        ("wide-flop-batched", &baseline["snapshot"]),
        ("wide-flop-seeded", &current["snapshots"]["seeded"]),
    ] {
        replay(
            &fixtures["fixtures"]["128"],
            budget,
            lanes,
            schedule,
            snapshot.clone(),
        );
    }
}

fn replay(game: &Value, budget: u64, lanes: usize, schedule: &str, mut expected: Value) {
    let request = json!({
        "game": game,
        "trainingSchedule": schedule,
        "options": {
            "memoryBudgetBytes": budget,
            "targetPotFraction": 0.005,
        },
    })
    .to_string();

    let plan = RiverSolve::plan(&request, lanes).unwrap();
    assert!(plan.fits);
    assert_eq!(plan.maximum_private_rows, 128);

    let mut solve = RiverSolve::from_json(&request).unwrap();
    let updates = u32::try_from(expected["iterations"].as_u64().unwrap()).unwrap();
    while solve.iterations() < updates {
        solve.step((updates - solve.iterations()).min(64)).unwrap();
    }
    let snapshot = solve.check().unwrap();
    assert_eq!(snapshot.estimated_peak_bytes, plan.estimated_peak_bytes);
    assert!(snapshot.quality.qualified);
    assert!(snapshot.quality.nash_conv_bb <= 0.005 * snapshot.quality.starting_pot_bb);
    let view = solve.view(&snapshot.strategy_key, &[]).unwrap();
    assert_eq!(view.rows.len(), 128);

    // The projection tracks scratch and threads independently of the served
    // probabilities. Browser JSON encodes whole-number f64 fields as integers.
    expected["estimatedPeakBytes"] = json!(plan.estimated_peak_bytes);
    for field in ["startingPotBb", "conservationResidualBb"] {
        let number = expected["quality"][field].as_f64().unwrap();
        expected["quality"][field] = json!(number);
    }
    assert_eq!(serde_json::to_value(snapshot).unwrap(), expected);
}
