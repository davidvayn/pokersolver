//! Bounded native audit of frozen policies on a common larger betting tree.
#[path = "support/menu_response.rs"]
mod response;

use postflop_core::{
    allocation,
    river::{RiverSolve, Snapshot, SolveOptions},
    rules::{BettingRules, Size},
    GameSpec, ValidatedGame,
};
use response::{evaluate_policy, Evaluation, Node, OffTree};
use serde::Deserialize;
use serde_json::{json, Value};
use std::{
    collections::BTreeMap,
    io::{self, Read},
    time::Instant,
};

const MENUS: [&str; 4] = ["original", "wide", "root", "raise"];
const AUDIT_MEMORY_BYTES: u64 = 512 * 1024 * 1024;
const MAX_PUBLIC_NODES: u64 = 60_000;
const MAX_PAIR_NODE_BOUND: u64 = 6_000_000;

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct Input {
    cases: Vec<Case>,
    #[serde(default = "standard")]
    target_pot_fraction: f64,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct Case {
    id: String,
    family: String,
    split: String,
    games: BTreeMap<String, GameSpec>,
    #[serde(default)]
    diagnostics: Vec<Diagnostic>,
    #[serde(default = "default_updates")]
    max_updates: u32,
    #[serde(default)]
    fixed_updates: bool,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct Diagnostic {
    id: String,
    menu: String,
    game: GameSpec,
    note: Option<String>,
}

fn standard() -> f64 {
    0.005
}

fn default_updates() -> u32 {
    512
}

struct Solved {
    snapshot: Snapshot,
    root: Node,
    own: Evaluation,
    ms: f64,
    peak: Option<usize>,
}

struct Unmeasured {
    reason: String,
    code: &'static str,
}

impl Unmeasured {
    fn audit(reason: String) -> Self {
        Self {
            reason,
            code: "independent-audit",
        }
    }
}

impl From<postflop_core::CoreError> for Unmeasured {
    fn from(error: postflop_core::CoreError) -> Self {
        Self {
            reason: error.message,
            code: error.code,
        }
    }
}

type Outcome = Result<Solved, Unmeasured>;

fn solve(
    game: GameSpec,
    validated: &ValidatedGame,
    target: f64,
    max_updates: u32,
    fixed_updates: bool,
) -> Outcome {
    let options = SolveOptions {
        target_pot_fraction: target,
        memory_budget_bytes: AUDIT_MEMORY_BYTES,
    };
    let request = json!({"game": &game, "options": &options});
    let plan = RiverSolve::plan(&request.to_string(), 0)?;
    let pair_node_bound = plan.public_nodes_upper_bound.saturating_mul(
        validated
            .spec
            .ranges
            .iter()
            .map(|r| r.len() as u64)
            .product::<u64>(),
    );
    if !plan.fits
        || plan.public_nodes_upper_bound > MAX_PUBLIC_NODES
        || pair_node_bound > MAX_PAIR_NODE_BOUND
    {
        return Err(Unmeasured {
            reason: format!(
                "bounded native audit refused without pruning: publicNodesUpper={}, privatePairNodesUpper={}, projectedSolverBytes={}",
                plan.public_nodes_upper_bound, pair_node_bound, plan.estimated_peak_bytes,
            ),
            code: "audit-budget",
        });
    }
    let alloc = allocation::stats();
    allocation::reset_peak();
    let time = Instant::now();
    let mut solver = RiverSolve::new(game, options)?;
    let mut next_check = if fixed_updates {
        max_updates
    } else {
        16.min(max_updates)
    };
    let snapshot = loop {
        while solver.iterations() < next_check {
            solver.step((next_check - solver.iterations()).min(64))?;
        }
        let check = solver.check()?;
        if check.quality.qualified || check.iterations == max_updates {
            break check;
        }
        next_check = (next_check * 2).min(max_updates);
    };
    let ms = time.elapsed().as_secs_f64() * 1000.0;
    let peak = alloc.enabled.then(|| {
        allocation::stats()
            .peak_bytes
            .saturating_sub(alloc.live_bytes)
    });

    let raw = solver.policy_dump()?;
    drop(solver);
    if raw["snapshot"]["strategyKey"] != snapshot.strategy_key || snapshot.game_key != validated.key
    {
        return Err(Unmeasured::audit(
            "frozen strategy/game identity mismatch".into(),
        ));
    }
    let dump = serde_json::from_value(raw).map_err(|e| Unmeasured::audit(e.to_string()))?;
    let root = Node::import(validated, dump).map_err(Unmeasured::audit)?;
    let own = evaluate_policy(validated, &root, &root, OffTree::LargerControl)
        .map_err(Unmeasured::audit)?;
    let scale = 1e-8 * (1.0 + own.expanded.starting_pot_bb);
    for p in 0..2 {
        if (own.expanded.profile_value_bb[p] - snapshot.quality.profile_value_bb[p]).abs() > scale
            || (own.expanded.best_response_value_bb[p] - snapshot.quality.best_response_value_bb[p])
                .abs()
                > scale
            || (own.expanded.response_gain_bb[p] - snapshot.quality.response_gain_bb[p]).abs()
                > scale
        {
            return Err(Unmeasured::audit(format!(
                "independent evaluator differs from native snapshot for seat {p}"
            )));
        }
    }
    if own.added_nash_conv_bb > scale {
        return Err(Unmeasured::audit(
            "unchanged tree increased response gain".into(),
        ));
    }
    Ok(Solved {
        snapshot,
        root,
        own,
        ms,
        peak,
    })
}

fn solve_report(outcome: &Outcome) -> Value {
    match outcome {
        Ok(s) => json!({
            "status": if s.snapshot.quality.qualified {"qualified"} else {"iteration-limit-unqualified"},
            "snapshot": s.snapshot,
            "independentOwnTree": s.own.expanded,
            "noAddedActionsGainBb": s.own.added_response_gain_bb,
            "compatiblePrivateDeals": s.own.compatible_private_deals,
            "nativeSolveMs": s.ms,
            "nativeIncrementalAllocatorPeakBytes": s.peak,
        }),
        Err(error) => json!({"status":"unmeasured", "code":error.code, "reason":error.reason}),
    }
}

fn scaffold(game: &ValidatedGame) -> Value {
    let mut v = serde_json::to_value(&game.spec).expect("valid game");
    v.as_object_mut().unwrap().remove("betting");
    v
}

fn common_game(games: &BTreeMap<String, GameSpec>) -> GameSpec {
    let mut common = games["original"].clone();
    for game in games.values() {
        common.betting.include_all_in |= game.betting.include_all_in;
        common.betting.max_raises = match (common.betting.max_raises, game.betting.max_raises) {
            (Some(a), Some(b)) => Some(a.max(b)),
            _ => None,
        };
        for (target, addition) in common.betting.streets.iter_mut().zip(&game.betting.streets) {
            for p in 0..2 {
                target.bets[p].extend(addition.bets[p].iter().cloned());
                target.bets[p].sort_unstable();
                target.bets[p].dedup();
                target.raises[p].extend(addition.raises[p].iter().cloned());
                target.raises[p].sort_unstable();
                target.raises[p].dedup();
            }
        }
    }
    common
}

fn compare(
    tree_game: &ValidatedGame,
    control: &Outcome,
    candidate: &Outcome,
) -> Result<[Evaluation; 2], String> {
    let control = control.as_ref().map_err(|e| e.reason.clone())?;
    let candidate = candidate.as_ref().map_err(|e| e.reason.clone())?;
    let first = evaluate_policy(
        tree_game,
        &control.root,
        &candidate.root,
        OffTree::LargerControl,
    )?;
    let second = evaluate_policy(
        tree_game,
        &control.root,
        &candidate.root,
        OffTree::CheckCall,
    )?;
    let tolerance = 1e-8 * (1.0 + first.expanded.starting_pot_bb);
    for p in 0..2 {
        for result in [&first, &second] {
            if (result.restricted.profile_value_bb[p] - candidate.own.expanded.profile_value_bb[p])
                .abs()
                > tolerance
                || (result.restricted.best_response_value_bb[p]
                    - candidate.own.expanded.best_response_value_bb[p])
                    .abs()
                    > tolerance
            {
                return Err(format!(
                    "mapping changed shared policy or original response for seat {p}"
                ));
            }
        }
    }
    Ok([first, second])
}

fn comparison_report(
    result: &Result<[Evaluation; 2], String>,
    control: &Outcome,
    candidate: &Outcome,
) -> Value {
    match result {
        Ok([a, b]) => json!({
            "status": "measured",
            "controlQualified": control.as_ref().is_ok_and(|s| s.snapshot.quality.qualified),
            "candidateQualified": candidate.as_ref().is_ok_and(|s| s.snapshot.quality.qualified),
            "largerControlRows": a,
            "checkCall": b,
        }),
        Err(reason) => json!({"status":"unmeasured", "reason":reason}),
    }
}

fn validate_game(base: &ValidatedGame, spec: &GameSpec) -> Result<ValidatedGame, String> {
    let check = spec.clone().validate().map_err(|e| e.to_string())?;
    if scaffold(base) != scaffold(&check) || base.spec.betting.min_bet != check.spec.betting.min_bet
    {
        return Err(
            "menu changed cards, weight, stacks, units, pot, payoff, minimum bet or public state"
                .into(),
        );
    }
    Ok(check)
}

fn restored_size(before: &BettingRules, after: &BettingRules) -> Result<Value, String> {
    if before.max_raises != after.max_raises || before.include_all_in != after.include_all_in {
        return Err("single-size diagnostic changed the raise cap or all-in setting".into());
    }
    let mut addition: Option<(usize, &str, &Size, Vec<usize>)> = None;
    for (street, (old, new)) in before.streets.iter().zip(&after.streets).enumerate() {
        for (action, old, new) in [
            ("bet", &old.bets, &new.bets),
            ("raise", &old.raises, &new.raises),
        ] {
            for p in 0..2 {
                if old[p].iter().any(|s| !new[p].contains(s)) {
                    return Err("single-size diagnostic removed a candidate size".into());
                }
                for size in new[p].iter().filter(|s| !old[p].contains(s)) {
                    match &mut addition {
                        None => addition = Some((street, action, size, vec![p])),
                        Some((s, a, w, seats)) if (*s, *a, *w) == (street, action, size) => {
                            seats.push(p)
                        }
                        Some(_) => {
                            return Err(
                                "diagnostic restored more than one street/action/size".into()
                            )
                        }
                    }
                }
            }
        }
    }
    let (street, action, size, seats) = addition.ok_or("diagnostic added no configured size")?;
    Ok(
        json!({"street":(["flop","turn","river"][street]), "action":action, "size":size, "seats":seats}),
    )
}

fn run_case(case: Case, target: f64) -> Result<Value, String> {
    if case.games.len() != MENUS.len() || MENUS.iter().any(|m| !case.games.contains_key(*m)) {
        return Err("case needs exactly the four declared games".into());
    }
    if !(1..=4096).contains(&case.max_updates) || case.diagnostics.len() > 16 {
        return Err("case exceeds iteration/diagnostic bounds".into());
    }
    let base = case.games["original"]
        .clone()
        .validate()
        .map_err(|e| e.to_string())?;
    let mut cache = BTreeMap::new();
    let mut keys = BTreeMap::new();
    let mut within = BTreeMap::new();
    for menu in MENUS {
        let spec = &case.games[menu];
        let checked = validate_game(&base, spec)?;
        let result = cache.entry(checked.key.clone()).or_insert_with(|| {
            solve(
                spec.clone(),
                &checked,
                target,
                case.max_updates,
                case.fixed_updates,
            )
        });
        within.insert(menu, solve_report(result));
        keys.insert(menu, checked.key);
    }

    let expanded = common_game(&case.games);
    let expanded_validation = validate_game(&base, &expanded);
    if let Ok(checked) = &expanded_validation {
        cache.entry(checked.key.clone()).or_insert_with(|| {
            solve(
                expanded,
                checked,
                target,
                case.max_updates,
                case.fixed_updates,
            )
        });
    }
    let common_report = match &expanded_validation {
        Ok(game) => solve_report(&cache[&game.key]),
        Err(reason) => json!({"status":"unmeasured", "reason":reason}),
    };
    let mut comparisons = BTreeMap::new();
    for menu in MENUS {
        let result = match &expanded_validation {
            Ok(game) => {
                let control = &cache[&game.key];
                let candidate = &cache[&keys[menu]];
                comparison_report(&compare(game, control, candidate), control, candidate)
            }
            Err(e) => json!({"status":"unmeasured", "reason":e}),
        };
        comparisons.insert(menu, result);
    }

    let mut diagnostics = Vec::new();
    let mut ranking = Vec::new();
    for diag in case.diagnostics {
        let (Some(candidate_key), Ok(checked)) = (
            keys.get(diag.menu.as_str()),
            validate_game(&base, &diag.game),
        ) else {
            diagnostics.push(json!({"id":diag.id, "menu":diag.menu, "status":"unmeasured", "reason":"invalid diagnostic game or menu"}));
            continue;
        };
        let restored_size = match restored_size(
            &case.games[diag.menu.as_str()].betting,
            &checked.spec.betting,
        ) {
            Ok(value) => value,
            Err(reason) => {
                diagnostics.push(
                    json!({"id":diag.id, "menu":diag.menu, "status":"unmeasured", "reason":reason}),
                );
                continue;
            }
        };
        cache.entry(checked.key.clone()).or_insert_with(|| {
            solve(
                diag.game,
                &checked,
                target,
                case.max_updates,
                case.fixed_updates,
            )
        });
        let control = &cache[&checked.key];
        let candidate = &cache[candidate_key];
        let attacked = compare(&checked, control, candidate);
        let diagnostic_delta = match (&attacked, control, candidate) {
            (Ok([a, _]), Ok(c), Ok(s)) => Some(json!({
                "originalPolicyMinusRestoredPolicyGainBb": std::array::from_fn::<_, 2, _>(|p|
                    a.expanded.response_gain_bb[p] - c.own.expanded.response_gain_bb[p]),
                "originalPolicyMinusRestoredPolicyNashConvBb": a.expanded.nash_conv_bb - c.own.expanded.nash_conv_bb,
                "restoredMinusCandidateNativeSolveMs": c.ms - s.ms,
                "restoredMinusCandidateAllocatorPeakBytes": c.peak.zip(s.peak).map(|(c, s)| c as i64 - s as i64),
            })),
            _ => None,
        };
        let on_common = expanded_validation
            .as_ref()
            .map_err(|e| e.clone())
            .and_then(|g| compare(g, &cache[&g.key], control));
        if let (Ok([restored, _]), Ok(c), Ok(s)) = (&on_common, control, candidate) {
            if let Some(original) = comparisons[diag.menu.as_str()]["largerControlRows"]["expanded"]
                ["nashConvBb"]
                .as_f64()
            {
                let benefit = original - restored.expanded.nash_conv_bb;
                let added_ms = c.ms - s.ms;
                ranking.push((benefit, json!({
                    "id":diag.id, "menu":diag.menu, "bothPoliciesQualified":c.snapshot.quality.qualified && s.snapshot.quality.qualified,
                    "commonTreeReducedNashConvBb":benefit,
                    "addedNativeSolveMs":added_ms,
                    "addedAllocatorPeakBytes":c.peak.zip(s.peak).map(|(c,s)| c as i64-s as i64),
                    "reducedNashConvBbPerAddedSecond": (added_ms > 0.0).then_some(1000.0 * benefit / added_ms),
                })));
            }
        }
        diagnostics.push(json!({
            "id":diag.id, "menu":diag.menu, "note":diag.note, "restoredSize":restored_size,
            "restoredControl":solve_report(control),
            "restrictedAttack":comparison_report(&attacked, control, candidate),
            "restrictedTreeTradeoff":diagnostic_delta,
            "restoredPolicyOnCommonTree":expanded_validation.as_ref().map(|game|
                comparison_report(&on_common, &cache[&game.key], control)).ok(),
        }));
    }
    ranking.sort_by(|a, b| b.0.total_cmp(&a.0));
    Ok(json!({
        "id":case.id, "family":case.family, "split":case.split, "maxUpdates":case.max_updates,"fixedUpdates":case.fixed_updates,
        "board":base.spec.board, "startingStacksBb":base.spec.stacks.map(|s| s as f64 / f64::from(base.spec.units_per_bb)),
        "rangeRows":base.spec.ranges.each_ref().map(Vec::len),
        "withinMenus":within,
        "commonControl":common_report,
        "expandedAttacks":comparisons,
        "singleSizeDiagnostics":diagnostics,
        "restoredSizeRankingOnCommonTree":ranking.into_iter().map(|(_, data)| data).collect::<Vec<_>>(),
    }))
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut raw = String::new();
    io::stdin().take(8_388_609).read_to_string(&mut raw)?;
    if raw.len() > 8_388_608 {
        return Err("input exceeds 8MiB".into());
    }
    let input: Input = serde_json::from_str(&raw)?;
    if input.cases.is_empty()
        || input.cases.len() > 24
        || ![0.005, 0.01, 0.02].contains(&input.target_pot_fraction)
    {
        return Err("provide 1 to 24 cases and a Standard, Balanced or Quick target".into());
    }
    let cases: Vec<_> = input
        .cases
        .into_iter()
        .map(|case| {
            let id = case.id.clone();
            run_case(case, input.target_pot_fraction)
                .unwrap_or_else(|reason| json!({"id":id, "status":"unmeasured", "reason":reason}))
        })
        .collect();
    println!(
        "{}",
        serde_json::to_string_pretty(&json!({
            "schema":"postflop-betting-menu-audit-v1",
            "targetPotFraction":input.target_pot_fraction,
            "seatOrder":["OOP", "IP"],
            "scope":"Exact-card, rake-free heads-up conditional games with declared ranges and public starts. Larger menus and one-size attacks do not bound unrestricted Hold'em.",
            "payoffBasis":"Root incremental stack change, bb per conditional spot. Starting pot includes outstanding wagers. Exploitability is NashConv / 2.",
            "expansion":"Common configured action grid is the union per seat and street; maximum raise cap and any explicit all-in. Union can enable legal cross-grid interactions. Match by ordered public events and exact chip targets, with zero probability on newly available wagers at all originally present histories.",
            "largerControlRows":"Once an omitted wager changes the history, use both seats' fixed exact f64 average rows from the separately solved larger tree. Control qualification is recorded separately. No recomputation against a deviator.",
            "checkCall":"At histories absent from the candidate, both seats check if legal and call otherwise. Original rows remain fixed. This legal sensitivity policy is a diagnostic, not an estimate of human response.",
            "restrictedResponse":"With the same fixed extended policy pair, restrict each deviator to candidate actions at shared histories, then allow the full declared larger menu. Paired output reports the increase per seat.",
            "singleSizeDiagnostics":"The stated restored size is the only proposed addition per diagnostic tree. These restricted attacks do not bound full-game gains. Common-tree ranking uses the predeclared larger-control extension, and reports time and bytes separately.",
            "timeAndMemory":"Native serial construction, training and qualification through first qualifying 16-doubling checkpoint or case cap. With fixedUpdates, check only at the cap. Excludes planning preflight, dump, independent evaluation, startup and I/O. Native allocator-requested peak is incremental over live bytes before construction and excludes later audit work. No browser timing or RSS.",
            "limits":{"publicNodesUpper":MAX_PUBLIC_NODES, "privatePairNodesUpper":MAX_PAIR_NODE_BOUND, "solverBytes":AUDIT_MEMORY_BYTES},
            "cases":cases,
        }))?
    );
    Ok(())
}
