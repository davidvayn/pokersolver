//! Native-only recovery experiment. The serialized trunk is shared by every
//! recovery method. A dense control lives in a different process.
#[allow(dead_code)]
#[path = "support/cfrd.rs"]
mod cfrd;
#[path = "support/recovery_audit.rs"]
mod recovery_audit;
#[path = "support/scale_fixtures.rs"]
mod scale_fixtures;

use cfrd::{ChildSolver, Context, Options, Recipe, RecoveryMethod, Tree};
use postflop_core::{
    allocation,
    cards::Combo,
    game::ComboWeight,
    river::{RiverSolve, SolveOptions},
    GameSpec,
};
use serde_json::{json, Value};
use std::{cell::RefCell, fs, time::Instant};

fn fixture(name: &str) -> GameSpec {
    match name {
        "flop-unseen" => {
            let mut g = cfrd::specification("flop-dry");
            g.board = vec![4, 15, 33]; // 3c 5s Td
            g
        }
        "turn-weighted" | "turn-raise" => {
            let mut g = cfrd::specification("turn-dry");
            for (p, (a, b, w)) in [(44, 40, 0.25), (40, 41, 0.35)].into_iter().enumerate() {
                g.ranges[p].push(ComboWeight {
                    combo_key: Combo::new(a, b).key() as u16,
                    weight: w,
                });
            }
            if name == "turn-raise" {
                g.betting.max_raises = Some(1);
            }
            g
        }
        _ => scale_fixtures::fixture(name).unwrap_or_else(|| cfrd::specification(name)),
    }
}

fn dense(spec: GameSpec, start: Instant, budget_ms: Option<u64>) -> Value {
    let mut solve = match RiverSolve::new(
        spec,
        SolveOptions {
            target_pot_fraction: 0.005,
            memory_budget_bytes: 2_000_000_000,
        },
    ) {
        Ok(solve) => solve,
        Err(e) if e.code == "memory-budget" => return json!({"method":"dense","failure":e}),
        Err(e) => panic!("{e:?}"),
    };
    let snapshot = loop {
        solve.step(16).unwrap();
        let check = solve.check().unwrap();
        if check.quality.qualified
            || solve.iterations() >= 8192
            || budget_ms.is_some_and(|b| start.elapsed().as_millis() >= b as u128)
        {
            break check;
        }
    };
    json!({"method":"dense", "snapshot":snapshot, "gameKey":snapshot.game_key,
        "solveMs":start.elapsed().as_secs_f64()*1e3,"controlledPeakBytes":allocation::stats().peak_bytes})
}

// The independent evaluator observes actual rows before the child is dropped.
// It never contributes an action, reach or payoff to the reconstruction.
fn recover(recipe: &Recipe, method: RecoveryMethod, audit: bool) -> Value {
    let start = Instant::now();
    let (mut ctx, mut tree) = recipe.restore();
    ctx.recovery_method = method;
    let audit =
        audit.then(|| RefCell::new(recovery_audit::Audit::new(recipe).expect("audit inputs")));
    let err = RefCell::new(None);
    let result = if let Some(observer) = &audit {
        tree.try_evaluate_with_audits(
            &mut ctx,
            &recipe.options,
            &mut |path, reach, summary, child, values| {
                if let Err(e) = observer
                    .borrow_mut()
                    .observe_cut(path, reach, summary, child, values)
                {
                    err.borrow_mut().get_or_insert(e);
                }
            },
            &mut |path, protected, reach, summary, follow, child, values| {
                if let Err(e) = observer
                    .borrow_mut()
                    .observe_gadget(path, protected, reach, summary, follow, child, values)
                {
                    err.borrow_mut().get_or_insert(e);
                }
            },
        )
    } else {
        tree.try_evaluate(&mut ctx, &recipe.options)
    };
    let mut output = json!({
        "method":method.version(),"gameKey":ctx.game.key,"recipeKey":recipe.key,
        "recovery":{"solves":ctx.recovery_solves,"updates":ctx.recovery_updates,
            "gadgetLimitHits":ctx.recovery_gadget_limit_hits,"worstGadgetErrorBb":ctx.worst_recovery_gadget_error_bb,
            "cfvExcessLimitHits":ctx.recovery_limit_hits,"worstCfvExcessBb":ctx.worst_recovery_excess_bb,
            "buildMs":ctx.recovery_build_ns as f64 / 1e6, "solveMs":ctx.recovery_solve_ns as f64 / 1e6, "verifyMs":ctx.recovery_verify_ns as f64 / 1e6,"lp":ctx.recovery_lp},
    });
    match result {
        Err(e) => output["failure"] = json!(e),
        Ok(v) => {
            let pot = ctx.pot_bb();
            let profile: [f64; 2] =
                std::array::from_fn(|p| v.profile[p].iter().sum::<f64>() + pot / 2.);
            let response: [f64; 2] =
                std::array::from_fn(|p| v.best[p].iter().sum::<f64>() + pot / 2.);
            let gains: [f64; 2] = std::array::from_fn(|p| response[p] - profile[p]);
            output["quality"] = json!({"profileValueBb":profile,"bestResponseValueBb":response,
                "responseGainBb":gains,"nashConvBb":v.nash(),"exploitabilityBb":v.nash()/2.,
                "nashConvPercentPot":v.nash()*100./pot,"targetBb":0.005*pot,
                "qualified":v.nash()>=-1e-10&&v.nash()<=0.005*pot,
                "conservationResidualBb":(profile.iter().sum::<f64>()-pot).abs()});
            if let Some(observer) = audit {
                if let Some(e) = err.into_inner() {
                    output["auditError"] = json!(e);
                } else {
                    match observer.into_inner().finish(&v) {
                        Ok(report) => output["audit"] = json!(report),
                        Err(e) => output["auditError"] = json!(e),
                    }
                }
            }
        }
    }
    output["recoveryAndEvaluationMs"] = json!(start.elapsed().as_secs_f64() * 1e3);
    output
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    assert!(allocation::stats().enabled, "enable allocation-tracking");
    let spec = fixture(&args[1]);
    if args[0] == "fixture" {
        println!("{}", serde_json::to_string(&spec).unwrap());
        return;
    }
    let budget_ms = args
        .iter()
        .find_map(|s| s.strip_prefix("--budget-ms="))
        .map(|value| value.parse::<u64>().expect("integer time budget in ms"));
    let trunk_updates = args
        .iter()
        .find_map(|s| s.strip_prefix("--raise-updates="))
        .map(|value| {
            assert_eq!(args[1], "turn-raise");
            let updates = value.parse::<u32>().expect("integer update budget");
            assert!(matches!(updates, 1024 | 2048));
            updates
        })
        .or_else(|| {
            args.iter()
                .find_map(|s| s.strip_prefix("--flop-updates="))
                .map(|value| {
                    assert_eq!(args[1], "flop-scale-high-r4");
                    let updates = value.parse::<u32>().expect("integer update budget");
                    assert!(matches!(updates, 768 | 1024));
                    updates
                })
        })
        .unwrap_or(512);
    let options = Options {
        trunk_updates,
        child_solver: ChildSolver::SequenceForm,
        ..Options::default()
    };
    allocation::reset_peak();
    let start = Instant::now();
    if args[0] == "dense" {
        println!("{}", dense(spec, start, budget_ms));
        return;
    }
    assert!(
        spec.ranges.iter().all(|r| r.len() <= 8),
        "more than 8 hands requires dense mode"
    );
    let method = match args[2].as_str() {
        "dcfr" => RecoveryMethod::Dcfr,
        "sequence" => RecoveryMethod::SequenceForm,
        _ => panic!("expected dcfr or sequence"),
    };
    let audit = args.iter().any(|s| s == "--audit");
    let mut training = Value::Null;
    let encoded = match args[0].as_str() {
        "train" => {
            let mut ctx = Context::new(spec.clone());
            ctx.cut_before_river = options.cut_before_river;
            let reuse = !args.iter().any(|s| s == "--uncached");
            let reuse_children = reuse && !args.iter().any(|s| s == "--no-child-reuse");
            let reuse_basis = reuse && !args.iter().any(|s| s == "--no-basis-reuse");
            if reuse_basis {
                ctx.enable_basis_cache(reuse_children);
            } else if reuse {
                ctx.enable_sequence_cache(reuse_children);
            }
            let state = ctx.game.root();
            let mut tree = Tree::build(&mut ctx, state, true);
            let prep = start.elapsed();
            let train = Instant::now();
            // Stop only between complete updates. Never freeze a partial trunk
            // or attach a quality claim to a throughput measurement.
            if let Some(limit) = budget_ms {
                while tree.updates < options.trunk_updates && start.elapsed().as_millis() < limit as u128 {
                    tree.train(&mut ctx, &options, 1);
                }
            } else {
                tree.train(&mut ctx, &options, options.trunk_updates);
            }
            let ms = train.elapsed().as_secs_f64() * 1e3;
            let s = &ctx.sequence_stats;
            training = json!({"updates":tree.updates,"preparationMs":prep.as_secs_f64()*1e3,
                "trainingMs":ms,"trunkPublicNodes":tree.nodes(),"cuts":tree.cuts(),"reuse":reuse,
                "childSolves":ctx.child_solves,"childUpdates":ctx.child_updates,"childLimitHits":ctx.child_limit_hits,
                "worstChildErrorBb":ctx.worst_child_error_bb,"lpSuccesses":ctx.lp_successes,
                "lpFallbacks":ctx.lp_fallbacks,"lpPivots":ctx.lp_pivots,
                "reuseChildren":reuse_children,"childHits":s.child_hits,"savedPivots":s.saved_pivots,
                "reuseBasis":reuse_basis,"basisAttempts":s.basis_attempts,"basisHits":s.basis_hits,
                "basisRestarts":s.basis_restarts,
                "basisSavedPivots":s.basis_saved_pivots,"basisBuildPivots":s.basis_build_pivots,
                "buildMs":ctx.child_build_ns as f64/1e6,"childSolveMs":ctx.child_solve_ns as f64/1e6,
                "assemblyMs":s.assembly_ns as f64/1e6,"simplexMs":s.simplex_ns as f64/1e6,
                "extractionMs":s.extraction_ns as f64/1e6,
                "geometryHits":s.geometry_hits,"geometryMisses":s.geometry_misses,
                "payoffHits":s.payoff_hits,"payoffMisses":s.payoff_misses,
                "retainedBytes":s.retained_bytes,"peakRetainedBytes":s.peak_retained_bytes,
                "controlledPeakBytes":allocation::stats().peak_bytes});
            if tree.updates < options.trunk_updates {
                println!("{}", json!({"gameKey":ctx.game.key,"failure":{"kind":"training-time-limit"},
                    "options":options,"training":training}));
                return;
            }
            serde_json::to_vec(&tree.freeze(spec.clone(), options.clone())).unwrap()
        }
        "replay" => fs::read(&args[3]).unwrap(),
        _ => panic!(
            "train|replay SPOT dcfr|sequence RECIPE_PATH [--audit] [--uncached] [--no-child-reuse] [--no-basis-reuse] [--budget-ms=N] [--flop-updates=768|1024]"
        ),
    };
    let recipe: Recipe = serde_json::from_slice(&encoded).unwrap();
    assert_eq!(recipe.options, options);
    assert_eq!(recipe.updates, options.trunk_updates);
    assert_eq!(
        serde_json::to_value(&spec).unwrap(),
        serde_json::to_value(&recipe.game).unwrap()
    );
    let size = encoded.len();
    let save_ms = if args[0] == "train" {
        let io = Instant::now();
        fs::write(&args[3], &encoded).unwrap();
        io.elapsed().as_secs_f64() * 1e3
    } else {
        0.
    };
    drop(encoded);
    let mut report = recover(&recipe, method, audit);
    report["controlledPeakBytes"] = json!(allocation::stats().peak_bytes);
    report["solveMs"] = json!(start.elapsed().as_secs_f64() * 1e3 - save_ms);
    report["training"] = training;
    report["options"] = json!(options);
    report["recipeBytes"] = json!(size);
    println!("{report}");
}
