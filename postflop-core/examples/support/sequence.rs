//! Small river sequence-form adapter. Both players share the declared game;
//! no hidden-hand best responses, posterior renormalization or action pruning.
#[path = "small_lp.rs"]
mod small_lp;
use super::{leaf_values, merge, Context, Options, Reaches, Tree, Values};
use postflop_core::rules::Phase;
pub use small_lp::Failure;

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
    let f = Form::build(tree, ctx)?;
    let [nx, ny] = f.flows.each_ref().map(|f| f.count);
    let k = f.flows[1].rows.len();
    let mut payoff = vec![vec![0.0; ny]; nx];
    for (seq, id) in &f.terminals {
        for i in 0..ctx.n[0] {
            for j in 0..ctx.n[1] {
                payoff[seq[0][i]][seq[1][j]] +=
                    tree.nodes[*id].leaf[i * ctx.n[1] + j] * reach[0][i] * reach[1][j];
            }
        }
    }
    // One common scale, never per-hand rescaling or a reach threshold.
    let scale = payoff
        .iter()
        .flatten()
        .map(|x| x.abs())
        .fold(0.0, f64::max)
        .max(f64::MIN_POSITIVE);
    let mut a = vec![];
    let mut b = vec![];
    for (row, rhs) in f.flows[0].rows.iter().zip(&f.flows[0].rhs) {
        for sign in [1.0, -1.0] {
            let mut r = vec![0.0; nx + 2 * k];
            for (j, v) in row {
                r[*j] = sign * v;
            }
            a.push(r);
            b.push(sign * rhs);
        }
    }
    let dual_start = a.len();
    // Max f.v: E x=e, F^T v <= A^T x. v is free, represented v+ - v-.
    // Dual prices of the latter inequalities are the opponent's plan y.
    for j in 0..ny {
        let mut row = vec![0.0; nx + 2 * k];
        for i in 0..nx {
            row[i] = -payoff[i][j] / scale;
        }
        for (h, flow) in f.flows[1].rows.iter().enumerate() {
            for (seq, v) in flow {
                if *seq == j {
                    row[nx + h] = *v;
                    row[nx + k + h] = -*v;
                }
            }
        }
        a.push(row);
        b.push(0.0);
    }
    let mut c = vec![0.0; nx + 2 * k];
    for h in 0..k {
        c[nx + h] = f.flows[1].rhs[h];
        c[nx + k + h] = -f.flows[1].rhs[h];
    }
    let s = small_lp::solve(&a, &b, &c)?;
    let plans = [s.primal[..nx].to_vec(), s.dual[dual_start..].to_vec()];
    if !f.flow_ok(0, &plans[0]) || !f.flow_ok(1, &plans[1]) {
        return Err(Failure::Numerical);
    }
    let game_value: f64 = (0..nx)
        .flat_map(|i| (0..ny).map(move |j| (i, j)))
        .map(|(i, j)| plans[0][i] * payoff[i][j] * plans[1][j] / scale)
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
