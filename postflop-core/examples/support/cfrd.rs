//! Native CFR-D research adapter. No source policy, posterior revalidation,
//! learned leaf, sampled board or public caller. River children are disposable.
//! Uniform CFR trunk remains a control. The discounted-trunk pilot discounts
//! trunk realization averages AND CFV summaries with identical weights.
//! Disposable children/recovery use alternating DCFR(1.5,0,2). Only measured
//! original-game NashConv qualifies a recovered policy; no new theorem claimed.
use postflop_core::{
    cards::{all_combos, Combo},
    evaluator::evaluate,
    game::{GameSpec, ValidatedGame},
    rules::{Phase, Size, State},
};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::time::Instant;
#[path = "recovery.rs"]
mod recovery;
#[path = "sequence.rs"]
mod sequence;
#[path = "small_lp.rs"]
pub(crate) mod small_lp;
pub use recovery::{RecoveryFailure, RecoveryLpStats, RecoveryMethod};

pub type Vectors = [Vec<f64>; 2];
// The explicit pilot already refuses >8 holdings/seat; use stack scratch for
// those rows, not thousands of heap allocations per disposable solve. Stored
// summaries and policy rows still contain only the actual exact support.
pub type Reaches = [[f64; 8]; 2];
pub type CutAudit<'a> = dyn FnMut(&[String], &Reaches, &Vectors, &Tree, &Values) + 'a;
pub type GadgetAudit<'a> =
    dyn FnMut(&[String], usize, &Reaches, &[f64], &[f64], &Tree, &Values) + 'a;
fn zeros(n: [usize; 2]) -> Vectors {
    n.map(|n| vec![0.0; n])
}
fn ones(n: [usize; 2]) -> Reaches {
    std::array::from_fn(|p| std::array::from_fn(|h| if h < n[p] { 1.0 } else { 0.0 }))
}
fn normalized(v: &[f64]) -> Vec<f64> {
    let sum: f64 = v.iter().sum();
    if sum > 0.0 {
        v.iter().map(|x| x / sum).collect()
    } else {
        vec![1.0 / v.len() as f64; v.len()]
    }
}
#[derive(Clone, Debug)]
pub struct Values {
    pub profile: Reaches,
    pub best: Reaches,
}
impl Values {
    fn zero(_n: [usize; 2]) -> Self {
        Self {
            profile: [[0.0; 8]; 2],
            best: [[0.0; 8]; 2],
        }
    }
    pub fn nash(&self) -> f64 {
        (0..2)
            .map(|p| self.best[p].iter().sum::<f64>() - self.profile[p].iter().sum::<f64>())
            .sum()
    }
}
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct Options {
    pub trunk_updates: u32,
    pub child_max_updates: u32,
    pub child_error_bb: f64,
    pub recovery_max_updates: u32,
    pub recovery_error_bb: f64,
    pub discounted_trunk: bool,
    pub protect_best_response: bool,
    pub cut_before_river: bool,
    #[serde(default, skip_serializing_if = "ChildSolver::is_dcfr")]
    pub child_solver: ChildSolver,
}
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum ChildSolver {
    #[default]
    Dcfr,
    SequenceForm,
}
impl ChildSolver {
    fn is_dcfr(&self) -> bool {
        *self == Self::Dcfr
    }
}
fn algorithm(options: &Options) -> &'static str {
    match (options.discounted_trunk, options.child_solver) {
        (true, ChildSolver::Dcfr) => "source-free-cfrd-discounted-trunk-dcfr-child-v1",
        (false, ChildSolver::Dcfr) => "source-free-cfrd-uniform-trunk-dcfr-child-v1",
        (true, ChildSolver::SequenceForm) => {
            "source-free-cfrd-discounted-trunk-sequence-form-child-v1"
        }
        (false, ChildSolver::SequenceForm) => {
            "source-free-cfrd-uniform-trunk-sequence-form-child-v1"
        }
    }
}
impl Default for Options {
    fn default() -> Self {
        Self {
            trunk_updates: 64,
            child_max_updates: 2048,
            child_error_bb: 0.002,
            recovery_max_updates: 2048,
            recovery_error_bb: 0.0002,
            discounted_trunk: true,
            protect_best_response: true,
            cut_before_river: true,
            child_solver: ChildSolver::Dcfr,
        }
    }
}
#[derive(Clone, Debug)]
struct Bank {
    regret: Vec<f64>,
    average: Vec<f64>,
    frozen: Vec<f64>,
    actions: usize,
}
impl Bank {
    fn new(hands: usize, actions: usize) -> Self {
        Self {
            regret: vec![0.0; hands * actions],
            average: vec![0.0; hands * actions],
            frozen: vec![],
            actions,
        }
    }
    fn policy(&self, average: bool) -> Vec<f64> {
        if !self.frozen.is_empty() {
            return self.frozen.clone();
        }
        let mut result = vec![0.0; self.regret.len()];
        self.policy_into(average, &mut result);
        result
    }
    fn policy_into(&self, average: bool, result: &mut [f64]) {
        if !self.frozen.is_empty() {
            result.copy_from_slice(&self.frozen);
            return;
        }
        if average {
            result.copy_from_slice(&self.average);
        } else {
            for (dst, &src) in result.iter_mut().zip(&self.regret) {
                *dst = src.max(0.0);
            }
        }
        for row in result.chunks_exact_mut(self.actions) {
            let sum = row.iter().sum::<f64>();
            if sum > 0.0 {
                for x in row {
                    *x /= sum;
                }
            } else {
                row.fill(1.0 / self.actions as f64);
            }
        }
    }
    fn discount(&mut self, t: u32) {
        let pos = (t as f64).powf(1.5);
        let avg = (t as f64 / (t as f64 + 1.0)).powi(2);
        for x in &mut self.regret {
            *x *= if *x >= 0.0 { pos / (pos + 1.0) } else { 0.5 };
        }
        for x in &mut self.average {
            *x *= avg;
        }
    }
}
#[derive(Clone, Debug)]
struct Node {
    state: State,
    path: Vec<String>,
    children: Vec<usize>,
    bank: Option<Bank>,
    leaf: Vec<f64>,
    cut: Option<Vectors>,
}
#[derive(Clone, Debug)]
pub struct Tree {
    nodes: Vec<Node>,
    pub updates: u32,
    summary_weight: f64,
    game_key: String,
    pinned: Option<Options>,
}
pub struct Context {
    pub game: ValidatedGame,
    pub n: [usize; 2],
    pub cut_before_river: bool,
    holes: [Vec<Combo>; 2],
    // Bounded exact terminal-outcome cache; not a continuation-policy cache.
    outcomes: HashMap<Vec<u8>, Vec<[f64; 3]>>,
    pub child_solves: u64,
    pub child_updates: u64,
    pub child_limit_hits: u64,
    pub worst_child_error_bb: f64,
    pub max_live_child_nodes: usize,
    pub recovery_solves: u64,
    pub recovery_updates: u64,
    pub recovery_limit_hits: u64,
    pub worst_recovery_excess_bb: f64,
    pub recovery_gadget_limit_hits: u64,
    pub worst_recovery_gadget_error_bb: f64,
    pub child_build_ns: u128,
    pub child_solve_ns: u128,
    pub lp_attempts: u64,
    pub lp_successes: u64,
    pub lp_fallbacks: u64,
    pub lp_pivots: u64,
    pub recovery_method: RecoveryMethod,
    pub recovery_lp: RecoveryLpStats,
    pub recovery_build_ns: u128,
    pub recovery_solve_ns: u128,
    pub recovery_verify_ns: u128,
    sequence_training: Option<sequence::TrainingCache>,
    pub sequence_stats: sequence::SequenceStats,
}
impl Context {
    pub fn new(spec: GameSpec) -> Self {
        let game = spec.validate().unwrap();
        let all = all_combos();
        let holes = std::array::from_fn(|p| {
            game.spec.ranges[p]
                .iter()
                .map(|h| all[h.combo_key as usize])
                .collect::<Vec<_>>()
        });
        let n = holes.each_ref().map(Vec::len);
        assert!(
            n.iter().all(|n| *n > 0 && *n <= 8),
            "explicit native pilot support cap; no pruning"
        );
        Self {
            game,
            n,
            cut_before_river: true,
            holes,
            outcomes: HashMap::new(),
            child_solves: 0,
            child_updates: 0,
            child_limit_hits: 0,
            worst_child_error_bb: 0.0,
            max_live_child_nodes: 0,
            recovery_solves: 0,
            recovery_updates: 0,
            recovery_limit_hits: 0,
            worst_recovery_excess_bb: 0.0,
            recovery_gadget_limit_hits: 0,
            worst_recovery_gadget_error_bb: 0.0,
            child_build_ns: 0,
            child_solve_ns: 0,
            lp_attempts: 0,
            lp_successes: 0,
            lp_fallbacks: 0,
            lp_pivots: 0,
            recovery_method: RecoveryMethod::default(),
            recovery_lp: RecoveryLpStats::default(),
            recovery_build_ns: 0,
            recovery_solve_ns: 0,
            recovery_verify_ns: 0,
            sequence_training: None,
            sequence_stats: sequence::SequenceStats::default(),
        }
    }
    pub fn enable_sequence_cache(&mut self, reuse_children: bool) {
        self.sequence_training = Some(sequence::TrainingCache::new(reuse_children, false));
    }
    pub fn enable_basis_cache(&mut self, reuse_children: bool) {
        self.sequence_training = Some(sequence::TrainingCache::new(reuse_children, true));
    }
    pub fn reach(&self) -> Reaches {
        ones(self.n)
    }
    pub fn pot_bb(&self) -> f64 {
        self.game.starting_pot() as f64 / self.game.spec.units_per_bb as f64
    }
    fn pair(&self, board: &[u8], i: usize, j: usize) -> f64 {
        let a = self.holes[0][i];
        let b = self.holes[1][j];
        if a.overlaps(b)
            || a.cards()
                .iter()
                .chain(b.cards().iter())
                .any(|c| board.contains(c))
        {
            return 0.0;
        }
        let mut w = self.game.spec.ranges[0][i].weight * self.game.spec.ranges[1][j].weight
            / self.game.compatible_mass;
        for len in self.game.spec.board.len()..board.len() {
            w /= (48 - len) as f64;
        }
        w
    }
    pub fn masses(&self, board: &[u8], reach: &Reaches) -> Reaches {
        let mut m = [[0.0; 8]; 2];
        for i in 0..self.n[0] {
            for j in 0..self.n[1] {
                let w = self.pair(board, i, j);
                m[0][i] += w * reach[1][j];
                m[1][j] += w * reach[0][i];
            }
        }
        m
    }
    fn outcomes(&mut self, board: &[u8]) -> Vec<[f64; 3]> {
        if let Some(v) = self.outcomes.get(board) {
            return v.clone();
        }
        let mut out = vec![[0.0; 3]; self.n[0] * self.n[1]];
        for i in 0..self.n[0] {
            for j in 0..self.n[1] {
                if self.pair(board, i, j) == 0.0 {
                    continue;
                }
                let a = self.holes[0][i].cards();
                let b = self.holes[1][j].cards();
                let deck: Vec<_> = (0..52)
                    .filter(|c| !board.contains(c) && !a.contains(c) && !b.contains(c))
                    .collect();
                let mut add = |runout: &[u8]| {
                    let mut x = board.to_vec();
                    x.extend(runout);
                    x.extend(a);
                    let mut y = board.to_vec();
                    y.extend(runout);
                    y.extend(b);
                    let k = match evaluate(&x).cmp(&evaluate(&y)) {
                        std::cmp::Ordering::Less => 0,
                        std::cmp::Ordering::Equal => 1,
                        std::cmp::Ordering::Greater => 2,
                    };
                    out[i * self.n[1] + j][k] += 1.0;
                };
                match board.len() {
                    5 => add(&[]),
                    4 => {
                        for c in &deck {
                            add(&[*c]);
                        }
                    }
                    3 => {
                        for (k, c) in deck.iter().enumerate() {
                            for d in &deck[k + 1..] {
                                add(&[*c, *d]);
                            }
                        }
                    }
                    _ => unreachable!(),
                }
                let s: f64 = out[i * self.n[1] + j].iter().sum();
                for v in &mut out[i * self.n[1] + j] {
                    *v /= s;
                }
            }
        }
        if self.outcomes.len() >= 64 {
            self.outcomes.clear();
        }
        self.outcomes.insert(board.to_vec(), out.clone());
        out
    }
    fn leaf(&mut self, s: &State) -> Vec<f64> {
        let u = self.game.spec.units_per_bb as f64;
        let matched = s.street_bets[0].min(s.street_bets[1]);
        let pot = s.pot_before_street + 2 * matched;
        let behind = s.stacks[0] + s.street_bets[0] - matched;
        let initial = self.game.spec.stacks[0];
        let shift = self.pot_bb() / 2.0;
        let payoff = |win: usize| {
            ((behind as i64 - initial as i64) as f64
                + match win {
                    0 => 0.0,
                    1 => (pot / 2 + pot % 2) as f64,
                    _ => pot as f64,
                })
                / u
                - shift
        };
        let outcomes = if s.phase == Phase::Fold {
            None
        } else {
            Some(self.outcomes(&s.board))
        };
        (0..self.n[0])
            .flat_map(|i| (0..self.n[1]).map(move |j| (i, j)))
            .map(|(i, j)| {
                let w = self.pair(&s.board, i, j);
                w * if let Some(out) = &outcomes {
                    out[i * self.n[1] + j]
                        .iter()
                        .enumerate()
                        .map(|(k, p)| p * payoff(k))
                        .sum()
                } else {
                    payoff(if s.winner == Some(0) { 2 } else { 0 })
                }
            })
            .collect()
    }
}
impl Tree {
    pub fn build(ctx: &mut Context, state: State, cuts: bool) -> Self {
        let mut tree = Self {
            nodes: vec![],
            updates: 0,
            summary_weight: 0.0,
            game_key: ctx.game.key.clone(),
            pinned: None,
        };
        tree.add(ctx, state, vec![], cuts);
        tree
    }
    fn add(&mut self, ctx: &mut Context, state: State, path: Vec<String>, cuts: bool) -> usize {
        assert!(
            self.nodes.len() < 250_000,
            "native pilot public-node budget; no pruning"
        );
        let id = self.nodes.len();
        self.nodes.push(Node {
            state: state.clone(),
            path: path.clone(),
            children: vec![],
            bank: None,
            leaf: vec![],
            cut: None,
        });
        let boundary = if ctx.cut_before_river {
            state.board.len() == 4 && state.phase == Phase::Chance && !state.stacks.contains(&0)
        } else {
            state.board.len() == 5 && state.phase == Phase::Decision
        };
        if cuts && boundary {
            self.nodes[id].cut = Some(zeros(ctx.n));
            return id;
        }
        if matches!(state.phase, Phase::Fold | Phase::Showdown)
            || state.phase == Phase::Chance && state.stacks.contains(&0)
        {
            self.nodes[id].leaf = ctx.leaf(&state);
            return id;
        }
        let events: Vec<_> = if state.phase == Phase::Chance {
            (0..52)
                .filter(|c| !state.board.contains(c))
                .map(|c| format!("card:{c}"))
                .collect()
        } else {
            state
                .actions(&ctx.game.spec.betting)
                .iter()
                .map(|a| a.id.clone())
                .collect()
        };
        if state.phase == Phase::Decision {
            self.nodes[id].bank = Some(Bank::new(
                ctx.n[state.to_act.unwrap() as usize],
                events.len(),
            ));
        }
        for event in events {
            let next = if let Some(c) = event.strip_prefix("card:") {
                state
                    .deal(c.parse().unwrap(), &ctx.game.spec.betting)
                    .unwrap()
            } else {
                state.play(&event, &ctx.game.spec.betting).unwrap()
            };
            let mut next_path = path.clone();
            next_path.push(event);
            let child = self.add(ctx, next, next_path, cuts);
            self.nodes[id].children.push(child);
        }
        id
    }
    pub fn nodes(&self) -> usize {
        self.nodes.len()
    }
    pub fn cuts(&self) -> usize {
        self.nodes.iter().filter(|n| n.cut.is_some()).count()
    }
    pub fn audit_node(&self, id: usize) -> (&State, &[String], &[usize], Option<Vec<f64>>) {
        let node = &self.nodes[id];
        (
            &node.state,
            &node.path,
            &node.children,
            node.bank.as_ref().map(|b| b.policy(true)),
        )
    }
    pub fn train(&mut self, ctx: &mut Context, options: &Options, steps: u32) {
        assert_eq!(self.game_key, ctx.game.key);
        assert!(
            self.pinned.is_none(),
            "frozen recipes cannot resume training"
        );
        assert_eq!(ctx.cut_before_river, options.cut_before_river);
        assert!(
            self.nodes
                .iter()
                .all(|n| n.bank.as_ref().is_none_or(|b| b.frozen.is_empty())),
            "a frozen recipe is not resumable training state"
        );
        for _ in 0..steps {
            self.updates += 1;
            let factor = if options.discounted_trunk {
                (self.updates as f64 / (self.updates as f64 + 1.0)).powi(2)
            } else {
                1.0
            };
            self.summary_weight = self.summary_weight * factor + 1.0;
            self.walk(
                ctx,
                0,
                ctx.reach(),
                ctx.reach(),
                true,
                options.discounted_trunk,
                None,
                options,
            );
        }
    }
    fn walk(
        &mut self,
        ctx: &mut Context,
        id: usize,
        reach: Reaches,
        own: Reaches,
        train: bool,
        discount: bool,
        update: Option<usize>,
        options: &Options,
    ) -> Values {
        if self.nodes[id].cut.is_some() {
            if train {
                let state = &self.nodes[id].state;
                let mut v = Values::zero(ctx.n);
                let mut visit = |ctx: &mut Context, state: &State| {
                    let (value, error, updates) = if options.child_solver
                        == ChildSolver::SequenceForm
                        && ctx.sequence_training.is_some()
                    {
                        sequence::training_child(ctx, state, &reach, options)
                    } else {
                        let start = Instant::now();
                        let mut sub = Tree::build(ctx, state.clone(), false);
                        ctx.child_build_ns += start.elapsed().as_nanos();
                        ctx.max_live_child_nodes = ctx.max_live_child_nodes.max(sub.nodes());
                        let start = Instant::now();
                        let result = sub.solve_child(ctx, &reach, options);
                        ctx.child_solve_ns += start.elapsed().as_nanos();
                        result
                    };
                    ctx.child_solves += 1;
                    ctx.child_updates += updates as u64;
                    ctx.worst_child_error_bb = ctx.worst_child_error_bb.max(error);
                    if error > options.child_error_bb {
                        ctx.child_limit_hits += 1;
                    }
                    merge(ctx, &mut v, &value, None, None, 0, 0);
                };
                if state.phase == Phase::Chance {
                    // The deal transition resets betting identically for every
                    // legal card. Reuse its board allocation in public order.
                    let mut cards = (0..52).filter(|c| !state.board.contains(c));
                    let first = cards.next().unwrap();
                    let mut next = state.deal(first, &ctx.game.spec.betting).unwrap();
                    visit(ctx, &next);
                    for card in cards {
                        *next.board.last_mut().unwrap() = card;
                        visit(ctx, &next);
                    }
                } else {
                    visit(ctx, state);
                }
                let sum = self.nodes[id].cut.as_mut().unwrap();
                let factor = if discount {
                    (self.updates as f64 / (self.updates as f64 + 1.0)).powi(2)
                } else {
                    1.0
                };
                for p in 0..2 {
                    for h in 0..ctx.n[p] {
                        // Approximate mutual responses need not be exact
                        // equilibria. Profile CFVs can make Take constraints
                        // infeasible. An averaged CBR envelope upper-bounds the
                        // response to the unretained realization-average child
                        // strategy (convexity). Training still uses PROFILE
                        // values; never replace its payoff labels with BR EVs.
                        let safeguard = if options.protect_best_response {
                            v.best[p][h]
                        } else {
                            v.profile[p][h]
                        };
                        sum[p][h] = sum[p][h] * factor + safeguard;
                    }
                }
                return v;
            }
            unreachable!("use evaluate() for frozen cut reconstruction");
        }
        if !self.nodes[id].leaf.is_empty() {
            return leaf_values(ctx, &self.nodes[id].leaf, &reach);
        }
        let actor = self.nodes[id].state.to_act.map(|p| p as usize);
        let updating = train && update.is_none_or(|p| actor == Some(p));
        if updating && discount {
            if let Some(b) = self.nodes[id].bank.as_mut() {
                b.discount(self.updates);
            }
        }
        let actions = self.nodes[id].children.len();
        // Only the updating player's action values are needed after recursion.
        // Keep common small rows on the stack and retain wider menus in full.
        let cells = actor.map_or(0, |p| ctx.n[p] * actions);
        let mut inline = [0.0; 2 * 8 * 4];
        let mut wide;
        let scratch = if cells * 2 <= inline.len() {
            &mut inline[..cells * 2]
        } else {
            wide = vec![0.0; cells * 2];
            wide.as_mut_slice()
        };
        let (pi, values) = scratch.split_at_mut(cells);
        if let Some(bank) = &self.nodes[id].bank {
            bank.policy_into(!train, pi);
        }
        let mut out = Values::zero(ctx.n);
        if let Some(p) = actor {
            out.best[p][..ctx.n[p]].fill(f64::NEG_INFINITY);
        }
        for action in 0..actions {
            let child = self.nodes[id].children[action];
            let mut r = reach;
            let mut local = own;
            if let Some(p) = actor {
                for h in 0..ctx.n[p] {
                    let prob = pi[h * actions + action];
                    r[p][h] *= prob;
                    local[p][h] *= prob;
                }
            }
            let v = self.walk(ctx, child, r, local, train, discount, update, options);
            merge(ctx, &mut out, &v, actor, Some(pi), actions, action);
            if let Some(p) = actor.filter(|_| updating) {
                for h in 0..ctx.n[p] {
                    values[h * actions + action] = v.profile[p][h];
                }
            }
        }
        if let Some(p) = actor.filter(|_| updating) {
            let bank = self.nodes[id].bank.as_mut().unwrap();
            for h in 0..ctx.n[p] {
                for action in 0..actions {
                    let k = h * actions + action;
                    bank.regret[k] += values[k] - out.profile[p][h];
                    bank.average[k] += own[p][h] * pi[k];
                }
            }
        }
        out
    }
    fn optimize(
        &mut self,
        ctx: &mut Context,
        reach: &Reaches,
        take: Option<(usize, &[f64])>,
        max: u32,
        error: f64,
    ) -> (Values, f64, u32, Option<Bank>) {
        let mut take_bank = take.map(|(p, _)| Bank::new(ctx.n[p], 2));
        let mut result = Values::zero(ctx.n);
        let mut residual = f64::INFINITY;
        for t in 1..=max {
            self.updates = t;
            self.gadget(ctx, reach, take, &mut take_bank, true, Some(0));
            self.gadget(ctx, reach, take, &mut take_bank, true, Some(1));
            if t >= 16 && (t.is_power_of_two() || t == max) || t == max {
                result = self.gadget(ctx, reach, take, &mut take_bank, false, None);
                residual = self.child_error(ctx, &result);
                if residual <= error {
                    return (result, residual, t, take_bank);
                }
            }
        }
        (result, residual, max, take_bank)
    }
    fn child_error(&self, ctx: &Context, result: &Values) -> f64 {
        let masses = ctx.masses(&self.nodes[0].state.board, &ctx.reach());
        Self::child_error_with_masses(ctx, result, &masses)
    }
    fn child_error_with_masses(ctx: &Context, result: &Values, masses: &Reaches) -> f64 {
        (0..2)
            .flat_map(|p| (0..ctx.n[p]).map(move |h| (p, h)))
            .map(|(p, h)| {
                if masses[p][h] > 0.0 {
                    (result.best[p][h] - result.profile[p][h]).max(0.0) / masses[p][h]
                } else {
                    0.0
                }
            })
            .fold(0.0, f64::max)
    }
    // A rejected warm start must retry the original LP before DCFR fallback.
    // Use the same hand-level gate on both paths, including zero-reach hands.
    fn checked_child_error(&self, ctx: &Context, value: &Values, options: &Options) -> Option<f64> {
        let masses = ctx.masses(&self.nodes[0].state.board, &ctx.reach());
        Self::checked_child_error_with_masses(ctx, value, options, &masses)
    }
    fn checked_child_error_with_masses(
        ctx: &Context,
        value: &Values,
        options: &Options,
        masses: &Reaches,
    ) -> Option<f64> {
        if !value
            .profile
            .iter()
            .chain(&value.best)
            .flatten()
            .all(|x| x.is_finite())
        {
            return None;
        }
        let error = Self::child_error_with_masses(ctx, value, masses);
        (error <= options.child_error_bb).then_some(error)
    }
    fn solve_child(
        &mut self,
        ctx: &mut Context,
        reach: &Reaches,
        options: &Options,
    ) -> (Values, f64, u32) {
        self.solve_child_with(ctx, reach, options, sequence::solve)
    }
    fn solve_child_with(
        &mut self,
        ctx: &mut Context,
        reach: &Reaches,
        options: &Options,
        solve: impl FnOnce(
            &mut Tree,
            &mut Context,
            &Reaches,
        ) -> Result<(Values, usize), sequence::Failure>,
    ) -> (Values, f64, u32) {
        assert_eq!(
            self.updates, 0,
            "child solves start without retained training state"
        );
        if options.child_solver == ChildSolver::SequenceForm {
            ctx.lp_attempts += 1;
            if let Ok((value, pivots)) = solve(self, ctx, reach) {
                if let Some(error) = self.checked_child_error(ctx, &value, options) {
                    ctx.lp_successes += 1;
                    ctx.lp_pivots += pivots as u64;
                    return (value, error, 0);
                }
            }
            ctx.lp_fallbacks += 1;
            // Failed/numerically weak LP answers never survive into CFR.
            for n in &mut self.nodes {
                if let Some(b) = &mut n.bank {
                    b.frozen.clear();
                }
            }
        }
        let (value, error, updates, _) = self.optimize(
            ctx,
            reach,
            None,
            options.child_max_updates,
            options.child_error_bb,
        );
        (value, error, updates)
    }
    fn gadget(
        &mut self,
        ctx: &mut Context,
        reach: &Reaches,
        take: Option<(usize, &[f64])>,
        bank: &mut Option<Bank>,
        train: bool,
        update: Option<usize>,
    ) -> Values {
        let Some((p, values)) = take else {
            return self.walk(
                ctx,
                0,
                reach.clone(),
                ctx.reach(),
                train,
                true,
                update,
                &Options::default(),
            );
        };
        let updating = train && update == Some(p);
        let b = bank.as_mut().unwrap();
        if updating {
            b.discount(self.updates);
        }
        let pi = b.policy(!train);
        let mut r = reach.clone();
        let mut own = ctx.reach();
        for h in 0..ctx.n[p] {
            r[p][h] *= pi[h * 2 + 1];
            own[p][h] = pi[h * 2 + 1];
        }
        let mut v = self.walk(ctx, 0, r, own, train, true, update, &Options::default());
        let mass = ctx.masses(&self.nodes[0].state.board, reach);
        // Take has an ordinary constant-sum payoff per protected hand, while
        // its unnormalised counterfactual value equals the stored summary.
        let mut take_opp = vec![0.0; ctx.n[1 - p]];
        for h in 0..ctx.n[p] {
            let payoff = if mass[p][h] > 0.0 {
                values[h] / mass[p][h]
            } else {
                assert!(values[h].abs() < 1e-10);
                0.0
            };
            for k in 0..ctx.n[1 - p] {
                let (i, j) = if p == 0 { (h, k) } else { (k, h) };
                take_opp[k] -=
                    ctx.pair(&self.nodes[0].state.board, i, j) * reach[p][h] * pi[h * 2] * payoff;
            }
            let followed = v.profile[p][h];
            let value = pi[h * 2] * values[h] + pi[h * 2 + 1] * followed;
            if updating {
                b.regret[h * 2] += values[h] - value;
                b.regret[h * 2 + 1] += followed - value;
                b.average[h * 2] += pi[h * 2];
                b.average[h * 2 + 1] += pi[h * 2 + 1];
            }
            v.profile[p][h] = value;
            v.best[p][h] = values[h].max(v.best[p][h]);
        }
        for k in 0..ctx.n[1 - p] {
            v.profile[1 - p][k] += take_opp[k];
            v.best[1 - p][k] += take_opp[k];
        }
        v
    }
    pub fn evaluate(&mut self, ctx: &mut Context, options: &Options) -> Values {
        self.try_evaluate(ctx, options).expect("checked recovery")
    }
    pub fn try_evaluate(
        &mut self,
        ctx: &mut Context,
        options: &Options,
    ) -> Result<Values, RecoveryFailure> {
        self.evaluate_inner(ctx, options, &mut None, &mut None)
    }
    pub fn try_evaluate_with_audit(
        &mut self,
        ctx: &mut Context,
        options: &Options,
        observer: &mut CutAudit<'_>,
    ) -> Result<Values, RecoveryFailure> {
        self.evaluate_inner(ctx, options, &mut Some(observer), &mut None)
    }
    pub fn try_evaluate_with_audits(
        &mut self,
        ctx: &mut Context,
        options: &Options,
        cut: &mut CutAudit<'_>,
        gadget: &mut GadgetAudit<'_>,
    ) -> Result<Values, RecoveryFailure> {
        self.evaluate_inner(ctx, options, &mut Some(cut), &mut Some(gadget))
    }
    fn evaluate_inner(
        &mut self,
        ctx: &mut Context,
        options: &Options,
        cut_audit: &mut Option<&mut CutAudit<'_>>,
        gadget_audit: &mut Option<&mut GadgetAudit<'_>>,
    ) -> Result<Values, RecoveryFailure> {
        assert_eq!(self.game_key, ctx.game.key);
        if let Some(pinned) = &self.pinned {
            assert_eq!(
                pinned, options,
                "recovery settings are part of the frozen identity"
            );
        }
        self.eval_at(ctx, 0, ctx.reach(), options, cut_audit, gadget_audit)
    }
    fn eval_at(
        &mut self,
        ctx: &mut Context,
        id: usize,
        reach: Reaches,
        options: &Options,
        cut_audit: &mut Option<&mut CutAudit<'_>>,
        gadget_audit: &mut Option<&mut GadgetAudit<'_>>,
    ) -> Result<Values, RecoveryFailure> {
        if let Some(summary) = &self.nodes[id].cut {
            let summary = summary.clone();
            let state = self.nodes[id].state.clone();
            let start = Instant::now();
            if ctx.recovery_method == RecoveryMethod::SequenceForm {
                recovery::preflight(&state, ctx)
                    .map_err(|failure| failure.at(&self.nodes[id].path, 0))?;
            }
            let mut combined = Tree::build(ctx, state.clone(), false);
            ctx.recovery_build_ns += start.elapsed().as_nanos();
            for reconstruct in 0..2 {
                let protected = 1 - reconstruct;
                let mut r = ctx.reach();
                r[reconstruct] = reach[reconstruct].clone();
                let start = Instant::now();
                let mut child = Tree::build(ctx, state.clone(), false);
                ctx.recovery_build_ns += start.elapsed().as_nanos();
                ctx.recovery_solves += 1;
                let start = Instant::now();
                let (gadget, error, updates, take) = match ctx.recovery_method {
                    RecoveryMethod::Dcfr => child.optimize(
                        ctx,
                        &r,
                        Some((protected, &summary[protected])),
                        options.recovery_max_updates,
                        options.recovery_error_bb,
                    ),
                    RecoveryMethod::SequenceForm => {
                        let (v, error, take) = recovery::solve(
                            &mut child,
                            ctx,
                            &r,
                            protected,
                            &summary[protected],
                            options.recovery_error_bb,
                        )
                        .map_err(|failure| failure.at(&self.nodes[id].path, reconstruct))?;
                        (v, error, 0, Some(take))
                    }
                };
                ctx.recovery_solve_ns += start.elapsed().as_nanos();
                ctx.recovery_updates += updates as u64;
                ctx.worst_recovery_gadget_error_bb = ctx.worst_recovery_gadget_error_bb.max(error);
                if error > options.recovery_error_bb {
                    ctx.recovery_gadget_limit_hits += 1;
                }
                if let Some(observer) = gadget_audit.as_deref_mut() {
                    let take_follow = take.as_ref().unwrap().policy(true);
                    observer(
                        &self.nodes[id].path,
                        protected,
                        &r,
                        &summary[protected],
                        &take_follow,
                        &child,
                        &gadget,
                    );
                }
                drop(take);
                for (dst, src) in combined.nodes.iter_mut().zip(&child.nodes) {
                    if src.state.to_act == Some(reconstruct as u8) {
                        dst.bank.as_mut().unwrap().frozen = src.bank.as_ref().unwrap().policy(true);
                    }
                }
            }
            let start = Instant::now();
            let v = combined.walk(
                ctx,
                0,
                reach.clone(),
                ctx.reach(),
                false,
                false,
                None,
                options,
            );
            // Test both extracted strategies against an unrestricted local CBR,
            // including hands with zero own trunk probability.
            let mass = ctx.masses(&state.board, &ctx.reach());
            for p in 0..2 {
                let excess = v.best[p]
                    .iter()
                    .zip(&summary[p])
                    .zip(&mass[p])
                    .map(|((a, b), m)| if *m > 0.0 { (a - b).max(0.0) / m } else { 0.0 })
                    .fold(0.0, f64::max);
                ctx.worst_recovery_excess_bb = ctx.worst_recovery_excess_bb.max(excess);
                if excess > options.recovery_error_bb {
                    ctx.recovery_limit_hits += 1;
                    if ctx.recovery_method == RecoveryMethod::SequenceForm {
                        return Err(
                            RecoveryFailure::unchecked(excess).at(&self.nodes[id].path, 1 - p)
                        );
                    }
                }
            }
            ctx.recovery_verify_ns += start.elapsed().as_nanos();
            if let Some(observer) = cut_audit.as_deref_mut() {
                observer(&self.nodes[id].path, &reach, &summary, &combined, &v);
            }
            return Ok(v);
        }
        if !self.nodes[id].leaf.is_empty() {
            return Ok(leaf_values(ctx, &self.nodes[id].leaf, &reach));
        }
        let actor = self.nodes[id].state.to_act.map(|p| p as usize);
        let pi = self.nodes[id].bank.as_ref().map(|b| b.policy(true));
        let children = self.nodes[id].children.clone();
        let a = children.len();
        let mut out = Values::zero(ctx.n);
        if let Some(p) = actor {
            out.best[p][..ctx.n[p]].fill(f64::NEG_INFINITY);
        }
        for (action, child) in children.into_iter().enumerate() {
            let mut r = reach.clone();
            if let Some(p) = actor {
                for h in 0..ctx.n[p] {
                    r[p][h] *= pi.as_ref().unwrap()[h * a + action];
                }
            }
            let v = self.eval_at(ctx, child, r, options, cut_audit, gadget_audit)?;
            merge(ctx, &mut out, &v, actor, pi.as_deref(), a, action);
        }
        Ok(out)
    }
    pub fn freeze(&self, spec: GameSpec, options: Options) -> Recipe {
        assert!(self.updates > 0);
        assert!(self.pinned.is_none() && self.summary_weight > 0.0);
        assert_eq!(spec.clone().validate().unwrap().key, self.game_key);
        let rows = self
            .nodes
            .iter()
            .enumerate()
            .filter(|(_, n)| n.bank.is_some() || n.cut.is_some())
            .map(|(id, n)| Record {
                id,
                path: n.path.clone(),
                policy: n.bank.as_ref().map(|b| b.policy(true)),
                cfv: n.cut.as_ref().map(|v| {
                    v.each_ref()
                        .map(|v| v.iter().map(|x| x / self.summary_weight).collect())
                }),
            })
            .collect();
        let mut r = Recipe {
            algorithm: algorithm(&options).into(),
            game: spec,
            options,
            updates: self.updates,
            rows,
            key: String::new(),
        };
        r.key = r.fingerprint();
        r
    }
}
fn leaf_values(ctx: &Context, leaf: &[f64], reach: &Reaches) -> Values {
    let mut out = Values::zero(ctx.n);
    for i in 0..ctx.n[0] {
        for j in 0..ctx.n[1] {
            let v = leaf[i * ctx.n[1] + j];
            out.profile[0][i] += reach[1][j] * v;
            out.profile[1][j] -= reach[0][i] * v;
        }
    }
    out.best = out.profile.clone();
    out
}
fn merge(
    ctx: &Context,
    out: &mut Values,
    v: &Values,
    actor: Option<usize>,
    policy: Option<&[f64]>,
    actions: usize,
    action: usize,
) {
    for p in 0..2 {
        for h in 0..ctx.n[p] {
            if actor == Some(p) {
                out.profile[p][h] += policy.unwrap()[h * actions + action] * v.profile[p][h];
                out.best[p][h] = out.best[p][h].max(v.best[p][h]);
            } else {
                out.profile[p][h] += v.profile[p][h];
                out.best[p][h] += v.best[p][h];
            }
        }
    }
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct Record {
    pub(crate) id: usize,
    pub(crate) path: Vec<String>,
    pub(crate) policy: Option<Vec<f64>>,
    pub(crate) cfv: Option<Vectors>,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct Recipe {
    pub algorithm: String,
    pub game: GameSpec,
    pub options: Options,
    pub updates: u32,
    pub rows: Vec<Record>,
    pub key: String,
}
impl Recipe {
    fn fingerprint(&self) -> String {
        let mut r = self.clone();
        r.key.clear();
        format!("{:x}", Sha256::digest(serde_json::to_vec(&r).unwrap()))
    }
    pub fn restore(&self) -> (Context, Tree) {
        assert_eq!(self.algorithm, algorithm(&self.options));
        assert_eq!(self.key, self.fingerprint());
        assert!(self.updates > 0 && self.updates <= 8192);
        assert!(self.options.child_max_updates > 0 && self.options.child_max_updates <= 8192);
        assert!(self.options.recovery_max_updates > 0 && self.options.recovery_max_updates <= 8192);
        assert!(self.options.child_error_bb.is_finite() && self.options.child_error_bb > 0.0);
        assert!(self.options.recovery_error_bb.is_finite() && self.options.recovery_error_bb > 0.0);
        let mut ctx = Context::new(self.game.clone());
        ctx.cut_before_river = self.options.cut_before_river;
        let state = ctx.game.root();
        let mut tree = Tree::build(&mut ctx, state, true);
        assert_eq!(
            self.rows.len(),
            tree.nodes
                .iter()
                .filter(|n| n.bank.is_some() || n.cut.is_some())
                .count()
        );
        let mut seen = vec![false; tree.nodes.len()];
        for row in &self.rows {
            assert!(!seen[row.id]);
            seen[row.id] = true;
            let n = &mut tree.nodes[row.id];
            assert_eq!(row.path, n.path);
            match (&row.policy, &mut n.bank) {
                (Some(pi), Some(b)) => {
                    assert_eq!(pi.len(), b.regret.len());
                    for p in pi.chunks(b.actions) {
                        assert!(p.iter().all(|x| x.is_finite() && *x >= 0.0 && *x <= 1.0));
                        assert!((p.iter().sum::<f64>() - 1.0).abs() < 1e-12);
                    }
                    b.frozen = pi.clone();
                    b.regret.clear();
                    b.average.clear();
                }
                (None, None) => {}
                _ => panic!("policy shape"),
            }
            match (&row.cfv, &mut n.cut) {
                (Some(v), Some(dst)) => {
                    assert_eq!(v.each_ref().map(Vec::len), ctx.n);
                    assert!(v.iter().flatten().all(|x| x.is_finite()));
                    *dst = v.clone();
                }
                (None, None) => {}
                _ => panic!("CFV shape"),
            }
        }
        tree.updates = self.updates;
        tree.pinned = Some(self.options.clone());
        (ctx, tree)
    }
}

#[cfg(test)]
#[allow(dead_code)]
impl Recipe {
    pub fn trunk_rows(&self) -> std::collections::BTreeMap<Vec<String>, Vec<f64>> {
        self.rows
            .iter()
            .filter_map(|r| r.policy.as_ref().map(|p| (r.path.clone(), p.clone())))
            .collect()
    }
    pub fn self_consistent_missing_record(&self) -> Self {
        let mut r = self.clone();
        r.rows.pop();
        r.key = r.fingerprint();
        r
    }
}
pub const SPOTS: &[&str] = &[
    "turn-dry",
    "turn-paired",
    "turn-flush",
    "flop-dry",
    "flop-paired",
    "flop-fresh-high",
    "flop-fresh-connected",
    "flop-fresh-monotone",
];
pub fn specification(id: &str) -> GameSpec {
    assert!(SPOTS.contains(&id));
    let data: serde_json::Value =
        serde_json::from_str(include_str!("../../../data/postflop/reference-v1.json")).unwrap();
    let mut g: GameSpec = serde_json::from_value(data["fixtures"][0]["game"].clone()).unwrap();
    g.board = match id {
        "turn-dry" => vec![0, 5, 10, 23],
        "turn-paired" => vec![32, 33, 14, 23],
        "turn-flush" => vec![2, 18, 30, 38],
        "flop-dry" => vec![0, 5, 10],
        "flop-paired" => vec![32, 33, 14],
        // Preselected before fresh-board measurements; all other inputs stay fixed.
        "flop-fresh-high" => vec![48, 37, 22],
        "flop-fresh-connected" => vec![16, 21, 26],
        "flop-fresh-monotone" => vec![2, 18, 34],
        _ => panic!("unknown pilot"),
    };
    g.pot_before_street = 2000;
    g.stacks = [2000; 2];
    g.street_bets = [0; 2];
    g.to_act = 0;
    g.acted = [false; 2];
    g.raises = 0;
    g.units_per_bb = 1000;
    g.last_full_raise = 1000;
    let holdings = [
        [Combo::new(51, 50), Combo::new(24, 25)],
        [Combo::new(51, 47), Combo::new(46, 45)],
    ];
    g.ranges = std::array::from_fn(|p| {
        holdings[p]
            .iter()
            .enumerate()
            .map(|(i, h)| postflop_core::game::ComboWeight {
                combo_key: h.key() as u16,
                weight: [[0.6, 0.4], [0.55, 0.45]][p][i],
            })
            .collect()
    });
    g.betting.max_raises = Some(0);
    g.betting.include_all_in = true;
    for street in &mut g.betting.streets {
        street.bets = [
            vec![Size::To { chips: 1000 }],
            vec![Size::To { chips: 1000 }],
        ];
        street.raises = [vec![], vec![]];
    }
    g
}

#[cfg(test)]
#[allow(dead_code)]
impl Tree {
    pub fn child_probe(
        ctx: &mut Context,
        external: Vectors,
        solver: ChildSolver,
        max: u32,
    ) -> (Values, f64) {
        Self::child_probe_card(ctx, external, solver, max, 28)
    }
    pub fn child_probe_card(
        ctx: &mut Context,
        external: Vectors,
        solver: ChildSolver,
        max: u32,
        card: u8,
    ) -> (Values, f64) {
        let state = ctx
            .game
            .root()
            .play("check", &ctx.game.spec.betting)
            .unwrap()
            .play("check", &ctx.game.spec.betting)
            .unwrap()
            .deal(card, &ctx.game.spec.betting)
            .unwrap();
        let mut tree = Tree::build(ctx, state, false);
        let mut reach = ctx.reach();
        for p in 0..2 {
            assert_eq!(external[p].len(), ctx.n[p]);
            reach[p][..ctx.n[p]].copy_from_slice(&external[p]);
        }
        let options = Options {
            child_solver: solver,
            child_max_updates: max,
            ..Options::default()
        };
        let (v, error, _) = tree.solve_child(ctx, &reach, &options);
        (v, error)
    }
    /// Import a *test oracle only*. CFR-D training never calls this interface.
    pub fn import_oracle(&mut self, ctx: &Context, dump: &serde_json::Value) {
        fn copy(t: &mut Tree, ctx: &Context, d: &serde_json::Value, id: usize, source: usize) {
            let node = &d["nodes"][source];
            assert_eq!(
                serde_json::to_value(&t.nodes[id].state).unwrap(),
                node["state"]
            );
            let actor = t.nodes[id].state.to_act;
            if let Some(b) = &mut t.nodes[id].bank {
                let p = actor.unwrap() as usize;
                let pi: Vec<_> = ctx.game.spec.ranges[p]
                    .iter()
                    .flat_map(|h| {
                        node["rows"]
                            .as_array()
                            .unwrap()
                            .iter()
                            .find(|r| r["comboKey"].as_u64() == Some(h.combo_key as u64))
                            .unwrap()["probabilities"]
                            .as_array()
                            .unwrap()
                            .iter()
                            .map(|x| x.as_f64().unwrap())
                            .collect::<Vec<_>>()
                    })
                    .collect();
                assert_eq!(pi.len(), b.regret.len());
                b.frozen = pi;
            }
            for child in t.nodes[id].children.clone() {
                let event = t.nodes[child].path.last().unwrap();
                let index = if let Some(c) = event.strip_prefix("card:") {
                    if !ctx.game.has_compatible_deal(&t.nodes[child].state.board) {
                        continue;
                    }
                    node["cards"]
                        .as_array()
                        .unwrap()
                        .iter()
                        .position(|x| x.as_u64() == Some(c.parse().unwrap()))
                        .unwrap()
                } else {
                    node["actions"]
                        .as_array()
                        .unwrap()
                        .iter()
                        .position(|x| x["id"] == *event)
                        .unwrap()
                };
                copy(
                    t,
                    ctx,
                    d,
                    child,
                    node["children"][index].as_u64().unwrap() as usize,
                );
            }
        }
        copy(self, ctx, dump, 0, 0);
    }
    pub fn test_zero_reach_child(ctx: &mut Context) -> (Values, f64) {
        let state = ctx
            .game
            .root()
            .play("check", &ctx.game.spec.betting)
            .unwrap()
            .play("check", &ctx.game.spec.betting)
            .unwrap()
            .deal(28, &ctx.game.spec.betting)
            .unwrap();
        let mut t = Self::build(ctx, state, false);
        let mut reach = ctx.reach();
        reach[0][0] = 0.0;
        let (v, error, _, _) = t.optimize(ctx, &reach, None, 2048, 0.002);
        (v, error)
    }
}
