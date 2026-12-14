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
            return Err(Failure::Budget);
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
            return Err(Failure::Budget);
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
    let mark = Instant::now();
    let form = Form::build(tree, ctx);
    let workspace = form.map(|form| {
        let workspace = Workspace::new(&form);
        (form, workspace)
    });
    ctx.sequence_stats.assembly_ns += mark.elapsed().as_nanos();
    let (form, mut workspace) = workspace?;
    solve_compiled(tree, ctx, reach, &form, &mut workspace, None)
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
    let solved = small_lp::solve(&workspace.a, &workspace.b, &workspace.c);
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
    let [nx, ny] = f.flows.each_ref().map(|flow| flow.count);
    let plans = [
        s.primal[..nx].to_vec(),
        s.dual[workspace.dual_start..].to_vec(),
    ];
    if !f.flow_ok(0, &plans[0]) || !f.flow_ok(1, &plans[1]) {
        return Err(Failure::Numerical);
    }
    let game_value: f64 = (0..nx)
        .flat_map(|i| (0..ny).map(move |j| (i, j)))
        .map(|(i, j)| plans[0][i] * workspace.payoff[i][j] * plans[1][j] / scale)
        .sum();
    if (game_value - s.value).abs() > 1e-8 * (1.0 + s.value.abs()) {
        return Err(Failure::Numerical);
    }
    for (id, n) in tree.nodes.iter_mut().enumerate() {
        if let Some(bank) = &mut n.bank {
            let p = n.state.to_act.unwrap() as usize;
            let actions = bank.actions;
            let mut pi = vec![];
            for h in 0..ctx.n[p] {
                let row: Vec<_> = (0..actions)
                    .map(|a| plans[p][f.actions[id][h * actions + a]].max(0.0))
                    .collect();
                pi.extend(super::normalized(&row));
            }
            bank.frozen = pi;
        }
    }
    // An ordinary LP equilibrium may prescribe arbitrary play at zero OWN
    // reach. Correct it by counterfactual, not joint-reach, best responses.
    for p in 0..2 {
        patch(tree, ctx, 0, *reach, p);
    }
    let value = tree.walk(
        ctx,
        0,
        *reach,
        ctx.reach(),
        false,
        false,
        None,
        &Options::default(),
    );
    Ok((value, s.pivots))
}
fn patch(tree: &mut Tree, ctx: &Context, id: usize, reach: Reaches, player: usize) -> Values {
    let node = &tree.nodes[id];
    if !node.leaf.is_empty() {
        return leaf_values(ctx, &node.leaf, &reach);
    }
    let actor = node.state.to_act.unwrap() as usize;
    let children = node.children.clone();
    let a = children.len();
    let mut pi = node.bank.as_ref().unwrap().policy(true);
    let mut values = vec![];
    for (action, child) in children.into_iter().enumerate() {
        let mut r = reach;
        for h in 0..ctx.n[actor] {
            r[actor][h] *= pi[h * a + action];
        }
        values.push(patch(tree, ctx, child, r, player));
    }
    if actor == player {
        for h in 0..ctx.n[player] {
            if reach[player][h] == 0.0 {
                let best = (0..a)
                    .max_by(|a, b| {
                        values[*a].best[player][h]
                            .total_cmp(&values[*b].best[player][h])
                            .then_with(|| b.cmp(a))
                    })
                    .unwrap();
                for action in 0..a {
                    pi[h * a + action] = if action == best { 1.0 } else { 0.0 };
                }
            }
        }
        tree.nodes[id].bank.as_mut().unwrap().frozen = pi.clone();
    }
    let mut out = Values::zero(ctx.n);
    out.best[actor][..ctx.n[actor]].fill(f64::NEG_INFINITY);
    for (action, v) in values.iter().enumerate() {
        merge(ctx, &mut out, v, Some(actor), Some(&pi), a, action);
    }
    out
}
