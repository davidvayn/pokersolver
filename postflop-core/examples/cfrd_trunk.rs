//! Native-only source-free CFR-D pilot. Production mode stays unchanged.
#[path = "support/cfrd.rs"]
#[cfg_attr(test, allow(dead_code))]
mod cfrd;
#[path = "support/wall_budget.rs"]
#[cfg_attr(test, allow(dead_code))]
mod wall_budget;
use postflop_core::{
    allocation,
    river::{RiverSolve, SolveOptions},
};
use serde_json::json;
use std::time::Instant;
fn main() {
    let process_work_start = Instant::now();
    let args: Vec<_> = std::env::args().skip(1).collect();
    assert!(
        args.len() >= 2,
        "dense|decomposed SPOT [trunk-updates] [child-max-updates] | wall SPOT total-ms reserve-ms"
    );
    let spec = cfrd::specification(&args[1]);
    assert!(allocation::stats().enabled, "enable allocation-tracking");
    allocation::reset_peak();
    let started = if args[0] == "wall" {
        process_work_start
    } else {
        Instant::now()
    };
    if args[0] == "dense" {
        let mut solve = RiverSolve::new(
            spec,
            SolveOptions {
                target_pot_fraction: 0.005,
                memory_budget_bytes: 2_000_000_000,
            },
        )
        .unwrap();
        let mut snapshot = None;
        while solve.iterations() < 8192 {
            solve.step(16).unwrap();
            let s = solve.check().unwrap();
            let done = s.quality.qualified;
            snapshot = Some(s);
            if done {
                break;
            }
        }
        let elapsed = started.elapsed().as_secs_f64() * 1000.0;
        let peak = allocation::stats().peak_bytes;
        println!(
            "{}",
            json!({"schema":"source-free-cfrd-pilot-v1","method":"dense","spot":args[1],"solveMs":elapsed,"controlledPeakBytes":peak,"snapshot":snapshot})
        );
        return;
    }
    assert!(args[0] == "decomposed" || args[0] == "wall");
    let mut wall = if args[0] == "wall" {
        Some(wall_budget::WallBudget::new(
            args[2].parse().unwrap(),
            args[3].parse().unwrap(),
            8192,
        ))
    } else {
        None
    };
    let mut options = cfrd::Options::default();
    if wall.is_none() {
        if let Some(n) = args.get(2) {
            options.trunk_updates = n.parse().unwrap();
        }
        if let Some(n) = args.get(3) {
            options.child_max_updates = n.parse().unwrap();
        }
    }
    options.discounted_trunk = !args.iter().any(|a| a == "--uniform-trunk");
    options.protect_best_response = !args.iter().any(|a| a == "--profile-summaries");
    options.cut_before_river = !args.iter().any(|a| a == "--after-river");
    if let Some(i) = args.iter().position(|a| a == "--child-solver") {
        options.child_solver = match args.get(i + 1).map(String::as_str) {
            Some("dcfr") => cfrd::ChildSolver::Dcfr,
            Some("sequence-form") => cfrd::ChildSolver::SequenceForm,
            _ => panic!("unknown child solver"),
        };
    }
    assert!(
        options.trunk_updates > 0
            && options.trunk_updates <= 8192
            && options.child_max_updates > 0
            && options.child_max_updates <= 8192
    );
    let mut ctx = cfrd::Context::new(spec.clone());
    ctx.cut_before_river = options.cut_before_river;
    let state = ctx.game.root();
    let mut tree = cfrd::Tree::build(&mut ctx, state, true);
    let preparation_ms = started.elapsed().as_secs_f64() * 1000.0;
    let training_start = Instant::now();
    if let Some(budget) = &mut wall {
        while budget.admit(started.elapsed()) {
            let step = Instant::now();
            tree.train(&mut ctx, &options, 1);
            budget.observe(step.elapsed());
        }
        options.trunk_updates = tree.updates;
    } else {
        tree.train(&mut ctx, &options, options.trunk_updates);
    }
    let training_ms = training_start.elapsed().as_secs_f64() * 1000.0;
    let child = json!({"solves":ctx.child_solves,"updates":ctx.child_updates,"limitHits":ctx.child_limit_hits,"worstErrorBb":ctx.worst_child_error_bb,"maxLiveChildNodes":ctx.max_live_child_nodes,"buildMs":ctx.child_build_ns as f64/1e6,"solveMs":ctx.child_solve_ns as f64/1e6,"lpAttempts":ctx.lp_attempts,"lpSuccesses":ctx.lp_successes,"lpFallbacks":ctx.lp_fallbacks,"lpPivots":ctx.lp_pivots});
    let nodes = tree.nodes();
    let cuts = tree.cuts();
    if tree.updates == 0 {
        let elapsed = started.elapsed().as_secs_f64() * 1000.0;
        println!(
            "{}",
            json!({"schema":"source-free-cfrd-wall-v1","method":"decomposed","spot":args[1],"gameKey":ctx.game.key,"options":options,"targetBb":ctx.pot_bb()*0.005,"qualified":false,"noStrategy":true,"nashConvBb":null,"recipeKey":null,"solveMs":elapsed,"controlledPeakBytes":allocation::stats().peak_bytes,"wallBudget":wall_report(wall.as_ref(),elapsed)})
        );
        return;
    }
    let encoded = serde_json::to_vec(&tree.freeze(spec, options.clone())).unwrap();
    let recipe_bytes = encoded.len();
    let recipe: cfrd::Recipe = serde_json::from_slice(&encoded).unwrap();
    drop(encoded);
    let training_peak = allocation::stats().peak_bytes;
    drop(tree);
    drop(ctx);
    let recovery_start = Instant::now();
    let (mut ctx, mut tree) = recipe.restore();
    let values = tree.evaluate(&mut ctx, &options);
    let recovery_ms = recovery_start.elapsed().as_secs_f64() * 1000.0;
    let nash = values.nash();
    let target = ctx.pot_bb() * 0.005;
    let profile: [f64; 2] =
        std::array::from_fn(|p| values.profile[p].iter().sum::<f64>() + ctx.pot_bb() / 2.0);
    let response: [f64; 2] =
        std::array::from_fn(|p| values.best[p].iter().sum::<f64>() + ctx.pot_bb() / 2.0);
    let elapsed = started.elapsed().as_secs_f64() * 1000.0;
    println!(
        "{}",
        json!({"schema":"source-free-cfrd-pilot-v1","method":"decomposed","spot":args[1],"gameKey":ctx.game.key,"recipeKey":recipe.key,"options":options,"sourcePolicyConstructed":false,"targetBb":target,"nashConvBb":nash,"qualified":nash<=target&&nash>=-1e-10,"profileValueBb":profile,"bestResponseValueBb":response,"conservationResidualBb":(profile.iter().sum::<f64>()-ctx.pot_bb()).abs(),"preparationMs":preparation_ms,"trainingMs":training_ms,"reconstructionAndEvaluationMs":recovery_ms,"solveMs":elapsed,"trainingControlledPeakBytes":training_peak,"controlledPeakBytes":allocation::stats().peak_bytes,"recipeBytes":recipe_bytes,"trunkPublicNodes":nodes,"riverCuts":cuts,"children":child,"recovery":{"solves":ctx.recovery_solves,"updates":ctx.recovery_updates,"gadgetLimitHits":ctx.recovery_gadget_limit_hits,"worstGadgetErrorBb":ctx.worst_recovery_gadget_error_bb,"cfvExcessLimitHits":ctx.recovery_limit_hits,"worstCfvExcessBb":ctx.worst_recovery_excess_bb},"wallBudget":wall_report(wall.as_ref(),elapsed),"scope":"Native exact-card small-support strategic flop/turn games; all legal public arrivals and all declared betting actions. Not the original large workload or a browser release."})
    );
}
fn wall_report(budget: Option<&wall_budget::WallBudget>, elapsed: f64) -> serde_json::Value {
    if let Some(b) = budget {
        let total = b.total_ms() as f64;
        json!({"requestedMs":b.total_ms(),"validationReserveMs":b.reserve_ms(),"longestUpdateMs":b.longest_ms(),"stopReason":b.reason(),"nativeBudgetMet":elapsed<=total,"overrunMs":(elapsed-total).max(0.0),"unusedMs":(total-elapsed).max(0.0)})
    } else {
        serde_json::Value::Null
    }
}
