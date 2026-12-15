//! Checked minimum-slack Take/Follow recovery at one frozen river cut.
//!
//! A column supplies one realization plan per public river. Its protected-hand
//! response vector sums every river before making a Take/Follow comparison.
//! Mixtures use own realization reach, not a row-wise probability average.
//! Convexity upper-bounds the mixture's per-hand CBR by the mixed column values.
//! A weighted protected response supplies a separate lower bound on minimum
//! uniform slack, using the other player's independently evaluated CBR.
use super::{sequence, small_lp, Bank, Context, Options, Reaches, Tree, Values};
use postflop_core::rules::{Phase, State};
use serde::Serialize;
use std::time::Instant;

const HANDS: usize = 8;
const MAX_RIVER_NODES: usize = 128;
const MAX_COLUMNS: usize = 24;
const WITNESS_TOLERANCE_BB: f64 = 1e-9;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum RecoveryMethod {
    #[default]
    Dcfr,
    SequenceForm,
}
impl RecoveryMethod {
    pub fn version(self) -> &'static str {
        match self {
            Self::Dcfr => "take-follow-dcfr-v1",
            Self::SequenceForm => "take-follow-minimum-slack-sequence-form-v2",
        }
    }
}

#[derive(Debug, Default, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct RecoveryLpStats {
    pub successes: u64,
    pub rounds: u64,
    pub river_solves: u64,
    pub river_pivots: u64,
    // Rejected attempts are separate from the accepted solutions' pivot total.
    pub river_pivot_limit_hits: u64,
    pub river_numerical_rejections: u64,
    pub river_rescale_attempts: u64,
    pub river_rescale_successes: u64,
    pub river_permutation_attempts: u64,
    pub river_permutation_successes: u64,
    pub river_strong_pivot_attempts: u64,
    pub river_strong_pivot_successes: u64,
    pub river_retry_exhausted: u64,
    pub worst_retry_pricing_gap_bb: f64,
    pub master_pivots: u64,
    pub master_rescale_attempts: u64,
    pub master_rescale_successes: u64,
    pub river_build_ns: u128,
    pub river_solve_ns: u128,
    pub master_solve_ns: u128,
    pub mix_ns: u128,
    pub verification_ns: u128,
    pub max_columns: usize,
    pub worst_checked_slack_bb: f64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum RecoveryFailureKind {
    Unsupported,
    Budget,
    Numerical,
    InfeasibleAtGate,
    Verification,
}

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct RecoveryFailure {
    pub kind: RecoveryFailureKind,
    pub message: &'static str,
    pub path: Vec<String>,
    pub reconstruct_seat: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub river_board: Option<Vec<u8>>,
    pub lower_bound_bb: Option<f64>,
    pub upper_bound_bb: Option<f64>,
}
impl RecoveryFailure {
    fn new(kind: RecoveryFailureKind, message: &'static str) -> Self {
        Self {
            kind,
            message,
            path: vec![],
            reconstruct_seat: None,
            river_board: None,
            lower_bound_bb: None,
            upper_bound_bb: None,
        }
    }
    fn bounds(mut self, lower: f64, upper: f64) -> Self {
        self.lower_bound_bb = lower.is_finite().then_some(lower);
        self.upper_bound_bb = upper.is_finite().then_some(upper);
        self
    }
    pub(super) fn at(mut self, path: &[String], reconstruct: usize) -> Self {
        self.path = path.to_vec();
        self.reconstruct_seat = Some(reconstruct);
        self
    }
    pub(super) fn unchecked(upper: f64) -> Self {
        Self::new(
            RecoveryFailureKind::Verification,
            "frozen rows failed an original-game recovery gate",
        )
        .bounds(f64::NAN, upper)
    }
}

/// Betting geometry is identical for every legal public river. Bound one
/// river's geometry before allocating the complete recovery tree.
pub(super) fn preflight(state: &State, ctx: &Context) -> Result<(), RecoveryFailure> {
    fn visit(state: &State, ctx: &Context, nodes: &mut usize, sequences: &mut [usize; 2]) -> bool {
        *nodes += 1;
        if *nodes > MAX_RIVER_NODES {
            return false;
        }
        if let Some(actor) = state.to_act {
            let p = actor as usize;
            let actions = state.actions(&ctx.game.spec.betting);
            sequences[p] += actions.len() * ctx.n[p];
            sequences[p] <= 128
                && actions.iter().all(|action| {
                    state
                        .play(&action.id, &ctx.game.spec.betting)
                        .is_ok_and(|child| visit(&child, ctx, nodes, sequences))
                })
        } else {
            matches!(state.phase, Phase::Fold | Phase::Showdown)
        }
    }
    let river = match (state.board.len(), &state.phase) {
        (4, Phase::Chance) if !state.stacks.contains(&0) => (0..52)
            .find(|c| !state.board.contains(c))
            .and_then(|c| state.deal(c, &ctx.game.spec.betting).ok()),
        (5, Phase::Decision) => Some(state.clone()),
        _ => None,
    }
    .ok_or_else(|| {
        RecoveryFailure::new(
            RecoveryFailureKind::Unsupported,
            "expected river chance or a river decision",
        )
    })?;
    let mut nodes = 0;
    let mut sequences = ctx.n;
    if !visit(&river, ctx, &mut nodes, &mut sequences) {
        return Err(RecoveryFailure::new(
            RecoveryFailureKind::Budget,
            "river geometry exceeds the sequence-form pilot cap",
        ));
    }
    Ok(())
}

struct Column {
    weights: [f64; HANDS],
    excess: [f64; HANDS],
    lower: f64,
}

struct Cut<'a> {
    /// The starts are positions in the complete chance tree, in preorder.
    rivers: Vec<(usize, State)>,
    reach: &'a Reaches,
    protected: usize,
    active: Vec<usize>,
    mass: [f64; HANDS],
    take: &'a [f64],
}

impl Cut<'_> {
    fn price(
        &self,
        ctx: &mut Context,
        weights: [f64; HANDS],
        mut mix: Option<(&mut [Vec<f64>], f64)>,
    ) -> Result<Column, RecoveryFailure> {
        let p = self.protected;
        let q = 1 - p;
        let scale = self
            .active
            .iter()
            .filter(|&&h| weights[h] > 0.0)
            .map(|&h| self.mass[h])
            .fold(1.0, f64::min);
        let mut priced_reach = *self.reach;
        for h in 0..ctx.n[p] {
            priced_reach[p][h] = if weights[h] == 0.0 {
                0.0
            } else {
                weights[h] * (scale / self.mass[h])
            };
            if weights[h] > 0.0 && priced_reach[p][h] == 0.0 {
                return Err(RecoveryFailure::new(
                    RecoveryFailureKind::Numerical,
                    "positive pricing weight underflowed",
                ));
            }
        }
        let mut upper = [0.0; HANDS];
        let mut response_lower = 0.0;
        for (offset, state) in &self.rivers {
            let start = Instant::now();
            let mut river = Tree::build(ctx, state.clone(), false);
            ctx.recovery_lp.river_build_ns += start.elapsed().as_nanos();
            let start = Instant::now();
            let solution = solve_priced_river(&mut river, ctx, &priced_reach, p);
            ctx.recovery_lp.river_solve_ns += start.elapsed().as_nanos();
            let (values, pivots) = solution.map_err(|mut failure| {
                failure.river_board = Some(state.board.clone());
                failure
            })?;
            ctx.recovery_lp.river_solves += 1;
            ctx.recovery_lp.river_pivots += pivots as u64;
            for (hi, v) in upper.iter_mut().zip(values.best[p]) {
                *hi += v;
            }
            // This pure-response witness is valid even if the priced LP is
            // approximate. The held-fixed protected river policy guarantees
            // this result against ANY reconstruction policy at that river.
            response_lower -= values.best[q]
                .iter()
                .zip(self.reach[q])
                .map(|(v, r)| v * r)
                .sum::<f64>();
            if let Some((rows, weight)) = mix.as_mut() {
                let start = Instant::now();
                add_realization(
                    &river,
                    0,
                    q,
                    [*weight; HANDS],
                    &mut rows[*offset..*offset + river.nodes.len()],
                );
                ctx.recovery_lp.mix_ns += start.elapsed().as_nanos();
            }
        }
        let mut excess = [0.0; HANDS];
        let mut target = 0.0;
        for &h in &self.active {
            excess[h] = (upper[h] - self.take[h]) / self.mass[h];
            target += weights[h] * (self.take[h] / self.mass[h]);
        }
        let raw_lower = response_lower / scale - target;
        let lower = raw_lower
            - WITNESS_TOLERANCE_BB * (1.0 + (response_lower / scale).abs() + target.abs());
        let weighted_upper = excess.iter().zip(weights).map(|(v, w)| v * w).sum::<f64>();
        if !lower.is_finite() || excess.iter().any(|v| !v.is_finite()) || lower > weighted_upper {
            return Err(RecoveryFailure::new(
                RecoveryFailureKind::Numerical,
                "inconsistent river response witnesses",
            ));
        }
        Ok(Column {
            weights,
            excess,
            lower: lower.max(0.0),
        })
    }
}

fn solve_priced_river(
    river: &mut Tree,
    ctx: &mut Context,
    priced_reach: &Reaches,
    protected: usize,
) -> Result<(Values, usize), RecoveryFailure> {
    let previous_pivot_limit_hits = ctx.recovery_lp.river_pivot_limit_hits;
    match sequence::solve(river, ctx, priced_reach) {
        Ok(solution) => return Ok(solution),
        Err(failure) => record_river_rejection(ctx, failure)?,
    }
    if ctx.recovery_lp.river_pivot_limit_hits == previous_pivot_limit_hits {
        if let Some(solution) =
            try_river_representations(river, ctx, priced_reach, protected, false)?
        {
            return Ok(solution);
        }
    }

    // Use the original LP once with a different pivot rule before changing its
    // representation. Give every attempt the same cap and independent check.
    let solved = sequence::solve_with_strong_pivots(river, ctx, priced_reach);
    if let Some(solution) = check_river_attempt(river, ctx, priced_reach, solved, true)? {
        return Ok(solution);
    }
    if let Some(solution) = try_river_representations(river, ctx, priced_reach, protected, true)? {
        return Ok(solution);
    }

    ctx.recovery_lp.river_retry_exhausted += 1;
    if ctx.recovery_lp.river_pivot_limit_hits > previous_pivot_limit_hits {
        return Err(RecoveryFailure::new(
            RecoveryFailureKind::Budget,
            "river LP reached its pivot limit and no bounded retry passed",
        ));
    }
    Err(RecoveryFailure::new(
        RecoveryFailureKind::Numerical,
        "river LP and bounded equivalent retries failed their checks",
    ))
}

fn try_river_representations(
    river: &mut Tree,
    ctx: &mut Context,
    priced_reach: &Reaches,
    protected: usize,
    strong_pivots: bool,
) -> Result<Option<(Values, usize)>, RecoveryFailure> {
    let solve = if strong_pivots {
        sequence::solve_with_strong_pivots
    } else {
        sequence::solve
    };
    let peak = priced_reach[protected].iter().copied().fold(0.0, f64::max);
    if peak > 0.0 {
        for factor in [1.0, 0.75, 1.25] {
            let mut proposal = *priced_reach;
            // A single positive scaling keeps all original weight ratios,
            // but changes the numerical representation of the LP.
            proposal[protected] = priced_reach[protected].map(|w| (w / peak) * factor);
            if proposal == *priced_reach
                || proposal[protected]
                    .iter()
                    .zip(priced_reach[protected])
                    .any(|(new, old)| !new.is_finite() || (*new == 0.0 && old > 0.0))
            {
                continue;
            }
            ctx.recovery_lp.river_rescale_attempts += 1;
            let solved = solve(river, ctx, &proposal);
            let pivot_limit = matches!(solved, Err(sequence::Failure::PivotLimit));
            if let Some(solution) =
                check_river_attempt(river, ctx, priced_reach, solved, strong_pivots)?
            {
                ctx.recovery_lp.river_rescale_successes += 1;
                return Ok(Some(solution));
            }
            if pivot_limit && !strong_pivots {
                return Ok(None);
            }
        }
    }

    // Alter pivot ordering without altering any public history, private
    // weight or payoff. Undo the exact permutation before evaluating rows.
    for seats in [[true, true], [true, false], [false, true]] {
        reverse_actions(river, seats);
        ctx.recovery_lp.river_permutation_attempts += 1;
        let solved = solve(river, ctx, priced_reach);
        reverse_actions(river, seats);
        let pivot_limit = matches!(solved, Err(sequence::Failure::PivotLimit));
        if let Some(solution) =
            check_river_attempt(river, ctx, priced_reach, solved, strong_pivots)?
        {
            ctx.recovery_lp.river_permutation_successes += 1;
            return Ok(Some(solution));
        }
        if pivot_limit && !strong_pivots {
            return Ok(None);
        }
    }
    Ok(None)
}

fn record_river_rejection(
    ctx: &mut Context,
    failure: sequence::Failure,
) -> Result<(), RecoveryFailure> {
    match failure {
        sequence::Failure::SizeLimit => Err(RecoveryFailure::new(
            RecoveryFailureKind::Budget,
            "river LP exceeds the bounded dimensions",
        )),
        sequence::Failure::PivotLimit => {
            ctx.recovery_lp.river_pivot_limit_hits += 1;
            Ok(())
        }
        // A finite river game has feasible realization plans and a finite
        // payoff. An infeasible/unbounded report here is numerical.
        sequence::Failure::Infeasible
        | sequence::Failure::Unbounded
        | sequence::Failure::Numerical => {
            ctx.recovery_lp.river_numerical_rejections += 1;
            Ok(())
        }
    }
}

fn check_river_attempt(
    river: &mut Tree,
    ctx: &mut Context,
    reach: &Reaches,
    attempt: Result<(Values, usize), sequence::Failure>,
    strong_pivots: bool,
) -> Result<Option<(Values, usize)>, RecoveryFailure> {
    ctx.recovery_lp.river_strong_pivot_attempts += u64::from(strong_pivots);
    match attempt {
        Ok((_, pivots)) => {
            if let Some(values) = check_retried_river(river, ctx, reach) {
                ctx.recovery_lp.river_strong_pivot_successes += u64::from(strong_pivots);
                return Ok(Some((values, pivots)));
            }
            ctx.recovery_lp.river_numerical_rejections += 1;
        }
        Err(failure) => record_river_rejection(ctx, failure)?,
    }
    Ok(None)
}

fn reverse_actions(tree: &mut Tree, seats: [bool; 2]) {
    for node in &mut tree.nodes {
        if let Some(bank) = &mut node.bank {
            if seats[node.state.to_act.unwrap() as usize] {
                node.children.reverse();
                for row in bank.frozen.chunks_exact_mut(bank.actions) {
                    row.reverse();
                }
            }
        }
    }
}

fn check_retried_river(river: &mut Tree, ctx: &mut Context, reach: &Reaches) -> Option<Values> {
    let values = river.walk(
        ctx,
        0,
        *reach,
        ctx.reach(),
        false,
        false,
        None,
        &Options::default(),
    );
    let gap: f64 = values
        .best
        .iter()
        .zip(reach)
        .flat_map(|(best, reach)| best.iter().zip(reach).map(|(v, w)| v * w))
        .sum();
    if !gap.is_finite()
        || gap < -WITNESS_TOLERANCE_BB
        || !values
            .profile
            .iter()
            .chain(&values.best)
            .flatten()
            .all(|v| v.is_finite())
    {
        return None;
    }
    ctx.recovery_lp.worst_retry_pricing_gap_bb =
        ctx.recovery_lp.worst_retry_pricing_gap_bb.max(gap);
    Some(values)
}

fn add_realization(tree: &Tree, id: usize, actor: usize, own: [f64; HANDS], rows: &mut [Vec<f64>]) {
    let node = &tree.nodes[id];
    if node.state.to_act == Some(actor as u8) {
        let bank = node.bank.as_ref().unwrap();
        for (a, child) in node.children.iter().enumerate() {
            let mut next = own;
            for (h, x) in next
                .iter_mut()
                .enumerate()
                .take(bank.frozen.len() / bank.actions)
            {
                let index = h * bank.actions + a;
                *x *= bank.frozen[index];
                rows[id][index] += *x;
            }
            add_realization(tree, *child, actor, next, rows);
        }
    } else {
        for child in &node.children {
            add_realization(tree, *child, actor, own, rows);
        }
    }
}

fn normalized_weights(weights: &mut [f64]) -> Result<(), RecoveryFailure> {
    let total: f64 = weights.iter().sum();
    if !total.is_finite() || total <= 0.0 {
        return Err(RecoveryFailure::new(
            RecoveryFailureKind::Numerical,
            "missing master realization or response weights",
        ));
    }
    for v in weights {
        *v /= total;
    }
    Ok(())
}

fn positive_excess(v: &[f64; HANDS]) -> f64 {
    v.iter().copied().fold(0.0, f64::max)
}

/// Minimize max(0, mixed column excess) using one nonnegative slack. Its
/// dual hand weights price a new column in 48 independent river games.
fn master(
    active: &[usize],
    columns: &[Column],
    stats: &mut RecoveryLpStats,
) -> Result<(Vec<f64>, [f64; HANDS]), RecoveryFailure> {
    let start = Instant::now();
    let n = columns.len();
    let mut a = vec![vec![1.0; n + 1], vec![-1.0; n + 1]];
    a[0][n] = 0.0;
    a[1][n] = 0.0;
    for &h in active {
        a.push(columns.iter().map(|c| c.excess[h]).chain([-1.0]).collect());
    }
    let mut b = vec![0.0; 2 + active.len()];
    b[0] = 1.0;
    b[1] = -1.0;
    let mut c = vec![0.0; n + 1];
    c[n] = -1.0;
    let mut result = small_lp::solve(&a, &b, &c);
    // The master is feasible (unbounded slack) and its objective is bounded
    // by zero. On a numerical rejection, change only the unit of slack.
    // Powers of two preserve the relative excesses exactly. Neither the
    // original-bb mixture bound nor the lower witness uses the scaled value.
    for units in [1024.0, 65536.0] {
        if result.is_ok()
            || matches!(
                result,
                Err(small_lp::Failure::SizeLimit | small_lp::Failure::PivotLimit)
            )
        {
            break;
        }
        stats.master_rescale_attempts += 1;
        for (&h, row) in active.iter().zip(&mut a[2..]) {
            for (cell, column) in row[..n].iter_mut().zip(columns) {
                *cell = column.excess[h] * units;
            }
        }
        result = small_lp::solve(&a, &b, &c);
        if result.is_ok() {
            stats.master_rescale_successes += 1;
        }
    }
    stats.master_solve_ns += start.elapsed().as_nanos();
    let solution = result.map_err(|e| match e {
        small_lp::Failure::SizeLimit | small_lp::Failure::PivotLimit => RecoveryFailure::new(
            RecoveryFailureKind::Budget,
            "protected-hand master LP exhausted its solve",
        ),
        _ => RecoveryFailure::new(
            RecoveryFailureKind::Numerical,
            "protected-hand master failed its checked LP",
        ),
    })?;
    stats.master_pivots += solution.pivots as u64;
    let mut mix: Vec<_> = solution.primal[..n].iter().map(|v| v.max(0.0)).collect();
    normalized_weights(&mut mix)?;
    let mut weights = [0.0; HANDS];
    for (&h, &d) in active.iter().zip(&solution.dual[2..]) {
        weights[h] = d.max(0.0);
    }
    Ok((mix, weights))
}

fn mixture_bound(columns: &[Column], mix: &[f64]) -> f64 {
    positive_excess(&std::array::from_fn(|h| {
        columns.iter().zip(mix).map(|(c, w)| c.excess[h] * w).sum()
    }))
}

pub(super) fn solve(
    tree: &mut Tree,
    ctx: &mut Context,
    reach: &Reaches,
    protected: usize,
    take: &[f64],
    gate: f64,
) -> Result<(Values, f64, Bank), RecoveryFailure> {
    let root = &tree.nodes[0];
    let mass = ctx.masses(&root.state.board, &ctx.reach())[protected];
    let take_mass = ctx.masses(&root.state.board, reach)[protected];
    let active: Vec<_> = (0..ctx.n[protected]).filter(|&h| mass[h] > 0.0).collect();
    if take.iter().zip(take_mass).any(|(v, m)| {
        !v.is_finite() || (m == 0.0 && v.abs() >= 1e-10) || (m > 0.0 && !(v / m).is_finite())
    }) {
        return Err(RecoveryFailure::new(
            RecoveryFailureKind::Numerical,
            "invalid Take value or compatible mass",
        ));
    }
    let rivers = if root.state.phase == Phase::Chance {
        root.children
            .iter()
            .map(|&id| (id, tree.nodes[id].state.clone()))
            .collect()
    } else {
        vec![(0, root.state.clone())]
    };
    let cut = Cut {
        rivers,
        reach,
        protected,
        active,
        mass,
        take,
    };
    let mut price_weights = mass;
    if !cut.active.is_empty() {
        normalized_weights(&mut price_weights)?;
    }
    let mut columns = vec![];
    let mut lower: f64 = 0.0;
    let mut upper = f64::INFINITY;
    let mut mix = None;
    for _ in 0..MAX_COLUMNS {
        ctx.recovery_lp.rounds += 1;
        let column = cut.price(ctx, price_weights, None)?;
        lower = lower.max(column.lower);
        let column_upper = positive_excess(&column.excess);
        upper = upper.min(column_upper);
        columns.push(column);
        ctx.recovery_lp.max_columns = ctx.recovery_lp.max_columns.max(columns.len());
        if column_upper <= gate {
            let mut single = vec![0.0; columns.len()];
            *single.last_mut().unwrap() = 1.0;
            mix = Some(single);
            break;
        }
        let (primal, mut dual) = master(&cut.active, &columns, &mut ctx.recovery_lp)?;
        let bound = mixture_bound(&columns, &primal);
        upper = upper.min(bound);
        if lower > upper + WITNESS_TOLERANCE_BB {
            return Err(RecoveryFailure::new(
                RecoveryFailureKind::Numerical,
                "inconsistent recovery bounds",
            )
            .bounds(lower, upper));
        }
        if lower > gate {
            return Err(RecoveryFailure::new(
                RecoveryFailureKind::InfeasibleAtGate,
                "checked response lower bound exceeds the recovery gate",
            )
            .bounds(lower, upper));
        }
        if bound <= gate {
            mix = Some(primal);
            break;
        }
        normalized_weights(&mut dual)?;
        if columns.iter().any(|column| column.weights == dual) {
            break;
        }
        price_weights = dual;
    }
    let mix = mix.ok_or_else(|| {
        RecoveryFailure::new(
            RecoveryFailureKind::Budget,
            "no feasible recovery or separating certificate within the column budget",
        )
        .bounds(lower, upper)
    })?;
    let reconstruct = 1 - protected;
    let start = Instant::now();
    let mut rows: Vec<Vec<f64>> = tree
        .nodes
        .iter()
        .map(|n| {
            if n.state.to_act == Some(reconstruct as u8) {
                vec![0.0; n.bank.as_ref().unwrap().regret.len()]
            } else {
                vec![]
            }
        })
        .collect();
    ctx.recovery_lp.mix_ns += start.elapsed().as_nanos();
    for (column, weight) in columns.iter().zip(mix) {
        if weight > 0.0 {
            let repeated = cut.price(ctx, column.weights, Some((&mut rows, weight)))?;
            if repeated.excess != column.excess {
                return Err(RecoveryFailure::new(
                    RecoveryFailureKind::Numerical,
                    "recovery column replay changed the response witness",
                ));
            }
        }
    }
    let start = Instant::now();
    for (node, row) in tree.nodes.iter_mut().zip(rows) {
        if let Some(bank) = node.bank.as_mut() {
            bank.frozen = if row.is_empty() {
                // Unused protected Follow rows are legal even though this
                // certificate plays Take. They are never installed in the game.
                bank.policy(true)
            } else {
                row.chunks_exact(bank.actions)
                    .flat_map(super::normalized)
                    .collect()
            };
        }
    }
    ctx.recovery_lp.mix_ns += start.elapsed().as_nanos();
    // A protected all-Take strategy gives the reconstructing seat zero gain.
    // The protected deviation still optimizes Follow across every river. This
    // is the original gadget and original maximum per-hand residual metric.
    let start = Instant::now();
    let mut take_bank = Some(Bank::new(ctx.n[protected], 2));
    take_bank.as_mut().unwrap().frozen = [1.0, 0.0].repeat(ctx.n[protected]);
    let values = tree.gadget(
        ctx,
        reach,
        Some((protected, take)),
        &mut take_bank,
        false,
        None,
    );
    let residual = tree.child_error(ctx, &values);
    let conservation: f64 = values
        .profile
        .iter()
        .zip(reach)
        .flat_map(|(values, reach)| values.iter().zip(reach).map(|(v, r)| v * r))
        .sum();
    ctx.recovery_lp.verification_ns += start.elapsed().as_nanos();
    if !values
        .profile
        .iter()
        .chain(&values.best)
        .flatten()
        .all(|v| v.is_finite())
        || residual > gate
        || !conservation.is_finite()
        || conservation.abs() > 1e-10
    {
        return Err(RecoveryFailure::unchecked(residual).bounds(lower, residual));
    }
    ctx.recovery_lp.successes += 1;
    ctx.recovery_lp.worst_checked_slack_bb = ctx.recovery_lp.worst_checked_slack_bb.max(residual);
    Ok((values, residual, take_bank.unwrap()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use postflop_core::{cards::Combo, game::ComboWeight, rules::Size};

    fn river_cut(ctx: &Context) -> State {
        let rules = &ctx.game.spec.betting;
        ctx.game
            .root()
            .play("check", rules)
            .unwrap()
            .play("check", rules)
            .unwrap()
    }

    #[test]
    fn four_hand_river_retries_pivot_exhaustion_and_checks_original_reach() {
        let mut spec = super::super::specification("flop-fresh-high");
        // The added holdings and original pricing reach come from the 512-update
        // flop-scale-high-r4 recipe at check-check, 2h, check-check, 2c.
        for (range, additions) in spec.ranges.iter_mut().zip([
            [(46, 42, 0.55), (36, 32, 0.35)],
            [(42, 38, 0.50), (39, 35, 0.40)],
        ]) {
            range.extend(additions.map(|(a, b, weight)| ComboWeight {
                combo_key: Combo::new(a, b).key() as u16,
                weight,
            }));
        }
        let mut ctx = Context::new(spec);
        let rules = &ctx.game.spec.betting;
        let state = [2, 0].into_iter().fold(ctx.game.root(), |state, card| {
            state
                .play("check", rules)
                .unwrap()
                .play("check", rules)
                .unwrap()
                .deal(card, rules)
                .unwrap()
        });
        let mut river = Tree::build(&mut ctx, state, false);
        let original_reach = [
            [
                0.4439421040743827,
                0.22621519935522325,
                0.0632521301482452,
                0.0020020436170216827,
            ],
            [
                0.012351782909862599,
                0.47264614400534805,
                0.5422149793810467,
                0.0011111139249668537,
            ],
        ]
        .map(|weights| {
            let mut reach = [0.0; HANDS];
            reach[..weights.len()].copy_from_slice(&weights);
            reach
        });
        let (values, _) = solve_priced_river(&mut river, &mut ctx, &original_reach, 0).unwrap();
        assert!(ctx.recovery_lp.river_pivot_limit_hits > 0);
        assert_eq!(ctx.recovery_lp.river_strong_pivot_successes, 1);
        assert_eq!(ctx.recovery_lp.river_retry_exhausted, 0);
        assert!(ctx.recovery_lp.worst_retry_pricing_gap_bb < WITNESS_TOLERANCE_BB);
        let own = ctx.reach();
        let checked = river.walk(
            &mut ctx,
            0,
            original_reach,
            own,
            false,
            false,
            None,
            &Options::default(),
        );
        assert_eq!(values.best, checked.best);
        assert_eq!(values.profile, checked.profile);
    }

    #[test]
    fn monotone_master_retry_keeps_the_original_slack_bound() {
        // Ac turn after checking through 2h 6h Th. The two pricing columns
        // separately miss the limit, but their realization mixture passes.
        let columns = [
            [-0.0003979557366240426, 0.00023503524182230643],
            [0.0006018158168665369, -0.00033333654504201987],
        ]
        .map(|entries| {
            let mut excess = [0.0; HANDS];
            excess[..2].copy_from_slice(&entries);
            Column {
                weights: [0.0; HANDS],
                excess,
                lower: 0.0,
            }
        });
        let mut stats = RecoveryLpStats::default();
        let (mix, _) = master(&[0, 1], &columns, &mut stats).unwrap();
        assert!(columns.iter().all(|c| positive_excess(&c.excess) > 0.0002));
        assert!(mixture_bound(&columns, &mix) < 0.0002);
        assert_eq!(stats.master_rescale_successes, 1);
    }

    #[test]
    fn mixed_columns_share_one_pre_river_protection_budget() {
        let mut a = [0.0; HANDS];
        a[..2].copy_from_slice(&[-1.0, 1.0]);
        let mut b = [0.0; HANDS];
        b[..2].copy_from_slice(&[1.0, -1.0]);
        let columns = [a, b].map(|excess| Column {
            weights: [0.0; HANDS],
            excess,
            lower: 0.0,
        });
        let (mix, _) = master(&[0, 1], &columns, &mut RecoveryLpStats::default()).unwrap();
        assert!(mix.iter().all(|w| (w - 0.5).abs() < 1e-10));
        assert!(mixture_bound(&columns, &mix) < 1e-10);
    }

    #[test]
    fn checks_feasible_and_separated_infeasible_full_river_cuts() {
        let mut ctx = Context::new(super::super::specification("turn-dry"));
        let state = river_cut(&ctx);
        preflight(&state, &ctx).unwrap();
        let mut reach = ctx.reach();
        reach[1][1] = 0.0;
        let mut tree = Tree::build(&mut ctx, state.clone(), false);
        let (_, residual, take) =
            solve(&mut tree, &mut ctx, &reach, 0, &[10.0, 10.0], 0.0002).unwrap();
        assert!(residual < 1e-12);
        assert_eq!(take.frozen, [1.0, 0.0, 1.0, 0.0]);
        assert_eq!(
            ctx.recovery_lp.river_solves, 96,
            "price and replay cover all 48 arrivals"
        );

        let reach = ctx.reach();
        let mut tree = Tree::build(&mut ctx, state, false);
        let failure = solve(&mut tree, &mut ctx, &reach, 0, &[-10.0, -10.0], 0.0002).unwrap_err();
        assert_eq!(failure.kind, RecoveryFailureKind::InfeasibleAtGate);
        assert!(failure.lower_bound_bb.unwrap() > 0.0002);
        assert!(failure.upper_bound_bb.unwrap() >= failure.lower_bound_bb.unwrap());
        assert_eq!(ctx.recovery_lp.successes, 1);
    }

    #[test]
    fn larger_recovery_geometry_refuses_before_allocating_a_tree() {
        let mut spec = super::super::specification("turn-dry");
        spec.stacks = [40_000; 2];
        spec.betting.max_raises = Some(4);
        let sizes = [2_500, 5_000, 7_500, 10_000]
            .map(|basis_points| Size::Pot { basis_points })
            .to_vec();
        spec.betting.streets[2].bets = [sizes.clone(), sizes.clone()];
        spec.betting.streets[2].raises = [sizes.clone(), sizes];
        let ctx = Context::new(spec);
        let failure = preflight(&river_cut(&ctx), &ctx).unwrap_err();
        assert_eq!(failure.kind, RecoveryFailureKind::Budget);
        assert_eq!(ctx.recovery_lp.river_solves, 0);
    }
}
