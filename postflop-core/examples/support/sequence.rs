//! Small river sequence-form adapter. Both players share the declared game;
//! no hidden-hand best responses, posterior renormalization or action pruning.
#[path = "sequence_training.rs"]
mod training;
use super::{leaf_values, merge, small_lp, Context, Options, Reaches, Tree, Values};
use postflop_core::rules::Phase;
pub use small_lp::Failure;
use std::time::Instant;
pub use training::{training_child, TrainingCache};

#[derive(Default)]
pub struct SequenceStats {
    pub assembly_ns: u128,
    pub simplex_ns: u128,
    pub extraction_ns: u128,
    pub geometry_hits: u64,
    pub geometry_misses: u64,
    pub payoff_hits: u64,
    pub payoff_misses: u64,
    pub child_hits: u64,
    pub saved_pivots: u64,
    pub basis_attempts: u64,
    pub basis_hits: u64,
    pub basis_restarts: u64,
    pub basis_saved_pivots: u64,
    pub basis_build_pivots: u64,
    pub retained_bytes: usize,
    pub peak_retained_bytes: usize,
}

struct Flow {
    count: usize,
    rows: Vec<Vec<(usize, f64)>>,
    rhs: Vec<f64>,
}
impl Flow {
    fn new(hands: usize) -> Self {
        Self {
            count: hands,
            rows: (0..hands).map(|h| vec![(h, 1.0)]).collect(),
            rhs: vec![1.0; hands],
        }
    }
}
struct Form {
    flows: [Flow; 2],
    actions: Vec<Vec<usize>>,
    terminals: Vec<([Vec<usize>; 2], usize)>,
}
impl Form {
    fn build(tree: &Tree, ctx: &Context) -> Result<Self, Failure> {
        if tree.nodes[0].state.board.len() != 5
            || tree.nodes.len() > 128
            || tree
                .nodes
                .iter()
                .any(|n| n.cut.is_some() || n.state.phase == Phase::Chance)
        {
            return Err(Failure::SizeLimit);
        }
        let mut f = Self {
            flows: ctx.n.map(Flow::new),
            actions: vec![vec![]; tree.nodes.len()],
            terminals: vec![],
        };
        f.visit(
            tree,
            ctx,
            0,
            std::array::from_fn(|p| (0..ctx.n[p]).collect()),
        )?;
        Ok(f)
    }
    fn visit(
        &mut self,
        tree: &Tree,
        ctx: &Context,
        id: usize,
        parent: [Vec<usize>; 2],
    ) -> Result<(), Failure> {
        let n = &tree.nodes[id];
        if !n.leaf.is_empty() {
            self.terminals.push((parent, id));
            return Ok(());
        }
        let p = n.state.to_act.ok_or(Failure::Numerical)? as usize;
        let a = n.children.len();
        let f = &mut self.flows[p];
        if f.count + ctx.n[p] * a > 128 {
            return Err(Failure::SizeLimit);
        }
        let offset = f.count;
        f.count += ctx.n[p] * a;
        self.actions[id] = (offset..f.count).collect();
        for h in 0..ctx.n[p] {
            let mut row = vec![(parent[p][h], -1.0)];
            for action in 0..a {
                row.push((offset + h * a + action, 1.0));
            }
            f.rows.push(row);
            f.rhs.push(0.0);
        }
        for (action, child) in n.children.iter().enumerate() {
            let mut next = parent.clone();
            for h in 0..ctx.n[p] {
                next[p][h] = offset + h * a + action;
            }
            self.visit(tree, ctx, *child, next)?;
        }
        Ok(())
    }
    fn flow_ok(&self, p: usize, x: &[f64]) -> bool {
        x.len() == self.flows[p].count
            && x.iter().all(|x| x.is_finite() && *x >= -1e-8)
            && self.flows[p]
                .rows
                .iter()
                .zip(&self.flows[p].rhs)
                .all(|(row, b)| (row.iter().map(|(j, v)| v * x[*j]).sum::<f64>() - b).abs() <= 1e-8)
    }
}
pub fn solve(
    tree: &mut Tree,
    ctx: &mut Context,
    reach: &Reaches,
) -> Result<(Values, usize), Failure> {
    solve_river(tree, ctx, reach, small_lp::solve)
}

pub(super) fn solve_with_strong_pivots(
    tree: &mut Tree,
    ctx: &mut Context,
    reach: &Reaches,
) -> Result<(Values, usize), Failure> {
    solve_river(tree, ctx, reach, small_lp::solve_with_strong_pivots)
}

fn solve_river(
    tree: &mut Tree,
    ctx: &mut Context,
    reach: &Reaches,
    simplex: impl FnOnce(&[Vec<f64>], &[f64], &[f64]) -> Result<small_lp::Solution, Failure>,
) -> Result<(Values, usize), Failure> {
    let mark = Instant::now();
    let form = Form::build(tree, ctx);
    let workspace = form.map(|form| {
        let workspace = Workspace::new(&form);
        (form, workspace)
    });
    ctx.sequence_stats.assembly_ns += mark.elapsed().as_nanos();
    let (form, mut workspace) = workspace?;
    solve_compiled_with(tree, ctx, reach, &form, &mut workspace, None, simplex)
}

struct Workspace {
    a: Vec<Vec<f64>>,
    b: Vec<f64>,
    c: Vec<f64>,
    payoff: Vec<Vec<f64>>,
    dual_start: usize,
}
impl Workspace {
    fn new(form: &Form) -> Self {
        let [nx, ny] = form.flows.each_ref().map(|flow| flow.count);
        let k = form.flows[1].rows.len();
        let dual_start = 2 * form.flows[0].rows.len();
        let mut a = vec![vec![0.0; nx + 2 * k]; dual_start + ny];
        let mut b = vec![0.0; a.len()];
        for (i, (row, rhs)) in form.flows[0]
            .rows
            .iter()
            .zip(&form.flows[0].rhs)
            .enumerate()
        {
            for (side, sign) in [1.0, -1.0].into_iter().enumerate() {
                for (j, v) in row {
                    a[2 * i + side][*j] = sign * v;
                }
                b[2 * i + side] = sign * rhs;
            }
        }
        // Max f.v: E x=e, F^T v <= A^T x. v is free, represented v+ - v-.
        // Dual prices of the latter inequalities are the opponent's plan y.
        for (h, flow) in form.flows[1].rows.iter().enumerate() {
            for (seq, v) in flow {
                a[dual_start + *seq][nx + h] = *v;
                a[dual_start + *seq][nx + k + h] = -*v;
            }
        }
        let mut c = vec![0.0; nx + 2 * k];
        for h in 0..k {
            c[nx + h] = form.flows[1].rhs[h];
            c[nx + k + h] = -form.flows[1].rhs[h];
        }
        Self {
            a,
            b,
            c,
            payoff: vec![vec![0.0; ny]; nx],
            dual_start,
        }
    }

    fn fill_payoff(&mut self, tree: &Tree, form: &Form, n: [usize; 2], reach: &Reaches) -> f64 {
        for row in &mut self.payoff {
            row.fill(0.0);
        }
        for (seq, id) in &form.terminals {
            for i in 0..n[0] {
                for j in 0..n[1] {
                    self.payoff[seq[0][i]][seq[1][j]] +=
                        tree.nodes[*id].leaf[i * n[1] + j] * reach[0][i] * reach[1][j];
                }
            }
        }
        // Use the same common scale and arithmetic order for every solve.
        let scale = self
            .payoff
            .iter()
            .flatten()
            .map(|x| x.abs())
            .fold(0.0, f64::max)
            .max(f64::MIN_POSITIVE);
        for (j, row) in self.a[self.dual_start..].iter_mut().enumerate() {
            for (i, payoff) in self.payoff.iter().enumerate() {
                row[i] = -payoff[j] / scale;
            }
        }
        scale
    }
}

fn solve_compiled(
    tree: &mut Tree,
    ctx: &mut Context,
    reach: &Reaches,
    f: &Form,
    workspace: &mut Workspace,
    retained: Option<(&mut small_lp::Basis, &Options)>,
) -> Result<(Values, usize), Failure> {
    solve_compiled_with(tree, ctx, reach, f, workspace, retained, small_lp::solve)
}

fn solve_compiled_with(
    tree: &mut Tree,
    ctx: &mut Context,
    reach: &Reaches,
    f: &Form,
    workspace: &mut Workspace,
    retained: Option<(&mut small_lp::Basis, &Options)>,
    simplex: impl FnOnce(&[Vec<f64>], &[f64], &[f64]) -> Result<small_lp::Solution, Failure>,
) -> Result<(Values, usize), Failure> {
    let mark = Instant::now();
    let scale = workspace.fill_payoff(tree, f, ctx.n, reach);
    ctx.sequence_stats.assembly_ns += mark.elapsed().as_nanos();
    let Workspace { a, b, c, .. } = workspace;
    if let Some((basis, options)) = retained {
        ctx.sequence_stats.basis_attempts += 1;
        let mark = Instant::now();
        let solved = basis.try_solve(a, b, c);
        ctx.sequence_stats.simplex_ns += mark.elapsed().as_nanos();
        if let Ok(solved) = solved {
            let mark = Instant::now();
            let result = extract(tree, ctx, reach, f, workspace, scale, solved);
            let checked = result
                .as_ref()
                .is_ok_and(|(values, _)| tree.checked_child_error(ctx, values, options).is_some());
            ctx.sequence_stats.extraction_ns += mark.elapsed().as_nanos();
            if checked {
                ctx.sequence_stats.basis_hits += 1;
                ctx.sequence_stats.basis_saved_pivots += basis.pivots() as u64;
                return result;
            }
        }
        ctx.sequence_stats.basis_restarts += 1;
    }
    let mark = Instant::now();
    let solved = simplex(&workspace.a, &workspace.b, &workspace.c);
    ctx.sequence_stats.simplex_ns += mark.elapsed().as_nanos();
    let mark = Instant::now();
    let result = extract(tree, ctx, reach, f, workspace, scale, solved?);
    ctx.sequence_stats.extraction_ns += mark.elapsed().as_nanos();
    result
}

fn extract(
    tree: &mut Tree,
    ctx: &mut Context,
    reach: &Reaches,
    f: &Form,
    workspace: &Workspace,
    scale: f64,
    s: small_lp::Solution,
) -> Result<(Values, usize), Failure> {
    let nx = f.flows[0].count;
    let plans = [&s.primal[..nx], &s.dual[workspace.dual_start..]];
    if !f.flow_ok(0, plans[0]) || !f.flow_ok(1, plans[1]) {
        return Err(Failure::Numerical);
    }
    let game_value: f64 = workspace
        .payoff
        .iter()
        .zip(plans[0])
        .flat_map(|(row, x)| {
            row.iter()
                .zip(plans[1])
                .map(move |(payoff, y)| x * payoff * y / scale)
        })
        .sum();
    if (game_value - s.value).abs() > 1e-8 * (1.0 + s.value.abs()) {
        return Err(Failure::Numerical);
    }
    for (id, n) in tree.nodes.iter_mut().enumerate() {
        if let Some(bank) = &mut n.bank {
            let p = n.state.to_act.unwrap() as usize;
            bank.frozen.clear();
            bank.frozen.extend(
                f.actions[id]
                    .iter()
                    .map(|&sequence| plans[p][sequence].max(0.0)),
            );
            for row in bank.frozen.chunks_exact_mut(bank.actions) {
                let sum: f64 = row.iter().sum();
                if sum > 0.0 {
                    for probability in row {
                        *probability /= sum;
                    }
                } else {
                    row.fill(1.0 / row.len() as f64);
                }
            }
        }
    }
    let mut deferred = Vec::with_capacity(tree.nodes.len() - 1);
    let value = patch_and_evaluate(tree, ctx, 0, *reach, &mut deferred);
    Ok((value, s.pivots))
}

// An LP equilibrium may prescribe arbitrary play at zero own reach. Patching
// those rows cannot change the reaches received by descendants, so the same
// traversal can patch both seats and evaluate the resulting policy. Use each
// child's counterfactual best response, including hands with zero own reach.
fn patch_and_evaluate(
    tree: &mut Tree,
    ctx: &Context,
    id: usize,
    reach: Reaches,
    deferred: &mut Vec<Values>,
) -> Values {
    let node = &tree.nodes[id];
    if !node.leaf.is_empty() {
        return leaf_values(ctx, &node.leaf, &reach);
    }
    let actor = node.state.to_act.unwrap() as usize;
    let a = node.children.len();
    let patch = reach[actor][..ctx.n[actor]].contains(&0.0);
    let start = deferred.len();
    if patch {
        deferred.resize(start + a, Values::zero(ctx.n));
    }
    let mut out = Values::zero(ctx.n);
    out.best[actor][..ctx.n[actor]].fill(f64::NEG_INFINITY);
    for action in 0..a {
        let node = &tree.nodes[id];
        let child = node.children[action];
        let policy = &node.bank.as_ref().unwrap().frozen;
        let mut r = reach;
        for h in 0..ctx.n[actor] {
            r[actor][h] *= policy[h * a + action];
        }
        let value = patch_and_evaluate(tree, ctx, child, r, deferred);
        if patch {
            deferred[start + action] = value;
        } else {
            let policy = &tree.nodes[id].bank.as_ref().unwrap().frozen;
            merge(ctx, &mut out, &value, Some(actor), Some(policy), a, action);
        }
    }
    if patch {
        let values = &deferred[start..];
        let policy = &mut tree.nodes[id].bank.as_mut().unwrap().frozen;
        for (h, row) in policy.chunks_exact_mut(a).enumerate() {
            if reach[actor][h] == 0.0 {
                let best = (0..a)
                    .max_by(|a, b| {
                        values[*a].best[actor][h]
                            .total_cmp(&values[*b].best[actor][h])
                            .then_with(|| b.cmp(a))
                    })
                    .unwrap();
                row.fill(0.0);
                row[best] = 1.0;
            }
        }
        for (action, value) in values.iter().enumerate() {
            merge(ctx, &mut out, value, Some(actor), Some(policy), a, action);
        }
        deferred.truncate(start);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    // The original extraction patches one seat at a time, then evaluates
    // the resulting policy from the root in a separate walk.
    fn reference_patch(
        tree: &mut Tree,
        ctx: &Context,
        id: usize,
        reach: Reaches,
        p: usize,
    ) -> [f64; 8] {
        let node = &tree.nodes[id];
        if !node.leaf.is_empty() {
            return leaf_values(ctx, &node.leaf, &reach).best[p];
        }
        let actor = node.state.to_act.unwrap() as usize;
        let children = node.children.clone();
        let a = children.len();
        let mut policy = node.bank.as_ref().unwrap().policy(true);
        let scores: Vec<_> = children
            .into_iter()
            .enumerate()
            .map(|(action, child)| {
                let mut r = reach;
                for h in 0..ctx.n[actor] {
                    r[actor][h] *= policy[h * a + action];
                }
                reference_patch(tree, ctx, child, r, p)
            })
            .collect();
        let mut best = [0.0; 8];
        for h in 0..ctx.n[p] {
            if actor == p {
                if reach[p][h] == 0.0 {
                    let action = (0..a)
                        .max_by(|a, b| {
                            scores[*a][h]
                                .total_cmp(&scores[*b][h])
                                .then_with(|| b.cmp(a))
                        })
                        .unwrap();
                    policy[h * a..(h + 1) * a].fill(0.0);
                    policy[h * a + action] = 1.0;
                }
                best[h] = scores
                    .iter()
                    .map(|v| v[h])
                    .fold(f64::NEG_INFINITY, f64::max);
            } else {
                for score in &scores {
                    best[h] += score[h];
                }
            }
        }
        tree.nodes[id].bank.as_mut().unwrap().frozen = policy;
        best
    }

    #[test]
    fn combined_patch_keeps_counterfactuals_and_frozen_rows_bit_identical() {
        let mut ctx = Context::new(super::super::specification("flop-fresh-high"));
        let rules = &ctx.game.spec.betting;
        let root = [24, 28].into_iter().fold(ctx.game.root(), |state, card| {
            state
                .play("check", rules)
                .unwrap()
                .play("check", rules)
                .unwrap()
                .deal(card, rules)
                .unwrap()
        });
        let mut tree = Tree::build(&mut ctx, root, false);
        for (id, node) in tree.nodes.iter_mut().enumerate() {
            if let Some(bank) = &mut node.bank {
                let p = node.state.to_act.unwrap() as usize;
                for h in 0..ctx.n[p] {
                    let row: Vec<_> = (0..bank.actions)
                        .map(|a| ((id + h + 2 * a) % 4) as f64)
                        .collect();
                    bank.frozen.extend(super::super::normalized(&row));
                }
            }
        }
        let tiny = f64::from_bits(1);
        for rows in [
            [[0.0, 0.0], [0.0, 0.0]],
            [[-0.0, 0.3], [1.1, 0.0]],
            [[tiny, 1.0], [0.6, tiny]],
            [[1.0, 1.0], [1.0, 1.0]],
        ] {
            let mut reach = [[0.0; 8]; 2];
            for p in 0..2 {
                reach[p][..2].copy_from_slice(&rows[p]);
            }
            let mut reference = tree.clone();
            for p in 0..2 {
                reference_patch(&mut reference, &ctx, 0, reach, p);
            }
            let own = ctx.reach();
            let expected = reference.walk(
                &mut ctx,
                0,
                reach,
                own,
                false,
                false,
                None,
                &Options::default(),
            );

            let mut actual = tree.clone();
            let result = patch_and_evaluate(&mut actual, &ctx, 0, reach, &mut vec![]);
            assert_eq!(
                result.profile.map(|row| row.map(f64::to_bits)),
                expected.profile.map(|row| row.map(f64::to_bits))
            );
            assert_eq!(
                result.best.map(|row| row.map(f64::to_bits)),
                expected.best.map(|row| row.map(f64::to_bits))
            );
            for (actual, expected) in actual.nodes.iter().zip(&reference.nodes) {
                if let Some(bank) = &actual.bank {
                    assert!(bank.frozen.iter().map(|v| v.to_bits()).eq(expected
                        .bank
                        .as_ref()
                        .unwrap()
                        .frozen
                        .iter()
                        .map(|v| v.to_bits())));
                }
            }
        }
    }
}
