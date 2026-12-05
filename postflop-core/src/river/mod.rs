//! Complete exact-card postflop DCFR. Each public history and private combo has its
//! own row. The average policy is frozen before evaluating or serving it.
mod kernel;
mod scratch;
mod tree;
mod view;
use crate::{
    game::{GameSpec, ValidatedGame},
    invalid,
    rules::{Phase, State},
    CoreError,
};
use kernel::{Hands, Support};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{collections::HashMap, sync::Arc};
use tree::Node;
pub use view::{RiverRow, RiverView};

pub const ALGORITHM: &str = "exact-river-dcfr-1.5-0-2-f64-v1";
pub const TURN_ALGORITHM: &str = "exact-turn-river-dcfr-1.5-0-2-f64-v1";
pub const FLOP_ALGORITHM: &str = "exact-flop-turn-river-dcfr-1.5-0-2-f64-v1";
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct SolveOptions {
    pub target_pot_fraction: f64,
    pub memory_budget_bytes: u64,
}
impl Default for SolveOptions {
    fn default() -> Self {
        Self {
            target_pot_fraction: 0.005,
            memory_budget_bytes: 536_870_912,
        }
    }
}
#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct SolveRequest {
    pub game: GameSpec,
    #[serde(default)]
    pub options: SolveOptions,
}

#[derive(Clone, Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Quality {
    pub profile_value_bb: [f64; 2],
    pub best_response_value_bb: [f64; 2],
    pub response_gain_bb: [f64; 2],
    pub nash_conv_bb: f64,
    pub exploitability_bb: f64,
    pub starting_pot_bb: f64,
    pub requested_target_bb: f64,
    pub requested_pot_fraction: f64,
    pub attained_pot_fraction: f64,
    pub probability_residual: f64,
    pub conservation_residual_bb: f64,
    pub qualified: bool,
}
#[derive(Clone, Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Snapshot {
    pub schema_version: u32,
    pub algorithm: &'static str,
    pub game_key: String,
    pub strategy_key: String,
    pub iterations: u32,
    pub nodes: usize,
    pub geometry_nodes: u64,
    pub board_contexts: usize,
    pub board_kernels: usize,
    pub layout: &'static str,
    pub combo_action_cells: usize,
    pub estimated_peak_bytes: u64,
    pub ev_basis: &'static str,
    pub quality: Quality,
}
pub struct RiverSolve {
    pub(super) game: ValidatedGame,
    nodes: Vec<Node>,
    boards: Vec<Vec<u8>>,
    hands: Vec<Hands>,
    context_kernel: Vec<usize>,
    regrets: Vec<f64>,
    average: Vec<f64>,
    policy: Vec<f64>,
    iterations: u32,
    estimate: u64,
    snapshot: Option<Snapshot>,
    options: SolveOptions,
    geometry_nodes: u64,
    scratch: Vec<scratch::Frame>,
}
impl RiverSolve {
    pub fn from_json(json: &str) -> Result<Self, CoreError> {
        if json.len() > crate::game::MAX_REQUEST_BYTES {
            return Err(invalid("request-size", "river request exceeds 1MiB"));
        }
        let request: SolveRequest =
            serde_json::from_str(json).map_err(|e| invalid("request", e.to_string()))?;
        Self::new(request.game, request.options)
    }
    pub fn new(spec: GameSpec, options: SolveOptions) -> Result<Self, CoreError> {
        if !options.target_pot_fraction.is_finite()
            || options.target_pot_fraction <= 0.0
            || options.target_pot_fraction > 0.005
        {
            return Err(invalid(
                "accuracy",
                "target must be positive and no looser than 0.5% of starting pot",
            ));
        }
        if !(16_777_216..=4_000_000_000).contains(&options.memory_budget_bytes) {
            return Err(invalid(
                "memory-budget",
                "explicit budget must be between 16MiB and 4GB",
            ));
        }
        let game = spec.validate()?;
        let census = crate::memory::estimate(&game);
        // Three f64 arrays (current and frozen policy share storage). The census
        // counts only board-legal rows; the flat layout retains blocked rows too,
        // so round up for one or two arrivals. Include cached exact board kernels,
        // recursive scratch and adapter/serialization allowance before allocation.
        let flop = game.spec.board.len() == 3;
        let (numerator, denominator) = if flop {
            (49 * 48, 47 * 46)
        } else if game.spec.board.len() == 4 {
            (48, 46)
        } else {
            (1, 1)
        };
        let contexts = if flop { 1 + 49 + 49 * 48 / 2 } else { 1 };
        let estimate = census
            .combo_action_cells
            .checked_mul(numerator)
            .and_then(|v| v.checked_add(denominator - 1))
            .map(|v| v / denominator)
            .and_then(|v| v.checked_mul(64))
            // Flops allow 256 bytes/public node plus 512/shared geometry node;
            // older roots keep the conservative 1024/public node projection.
            // Include Vec capacity growth even with tiny private supports.
            .and_then(|v| v.checked_add(census.metadata_bytes * if flop { 2 } else { 8 }))
            .and_then(|v| {
                v.checked_add(if flop {
                    census.visited_histories * 512
                } else {
                    0
                })
            })
            .and_then(|v| {
                v.checked_add(
                    16_777_216
                        + (game.spec.ranges[0].len() + game.spec.ranges[1].len()) as u64
                            * (4096 + if flop { contexts * 24 } else { 0 }),
                )
            })
            // Worst-case bounded-depth traversal storage (training plus one
            // simultaneous evaluation workspace). At most 16 configured sizes,
            // all-in and fold/call: 19 actions. The concrete pool is much smaller.
            .and_then(|v| {
                v.checked_add(
                    2 * 129 * 22 * 8 * game.spec.ranges.iter().map(Vec::len).max().unwrap() as u64,
                )
            });
        let Some(estimate) = estimate.filter(|_| census.complete) else {
            return Err(invalid(
                "tree-limit",
                "bounded census incomplete; revise the explicit tree before solving",
            ));
        };
        if estimate > options.memory_budget_bytes {
            return Err(invalid("memory-budget",format!("projected {estimate} bytes exceeds explicit budget {}; no actions or hands were removed",options.memory_budget_bytes)));
        }
        let (nodes, boards, cells) = tree::build(&game)?;
        let support = Arc::new(Support::new(&game));
        let mut cache = HashMap::new();
        let mut hands = Vec::new();
        // Session-local exact board-set cache, not a suit/policy symmetry. The
        // ordered contexts and all history-specific policy rows remain separate.
        let context_kernel = boards
            .iter()
            .map(|b| {
                let mask = b.iter().fold(0u64, |m, c| m | (1u64 << c));
                *cache.entry(mask).or_insert_with(|| {
                    let id = hands.len();
                    hands.push(Hands::new(support.clone(), b));
                    id
                })
            })
            .collect();
        let array = || -> Result<Vec<f64>, CoreError> {
            let mut v = Vec::new();
            v.try_reserve_exact(cells)
                .map_err(|_| invalid("allocation", "unable to allocate bounded river tables"))?;
            v.resize(cells, 0.0);
            Ok(v)
        };
        let scratch = scratch::frames(&nodes, game.spec.ranges.iter().map(Vec::len).max().unwrap());
        Ok(Self {
            game,
            nodes,
            boards,
            hands,
            context_kernel,
            regrets: array()?,
            average: array()?,
            policy: array()?,
            iterations: 0,
            estimate,
            snapshot: None,
            options,
            geometry_nodes: census.visited_histories,
            scratch,
        })
    }
    pub fn game_key(&self) -> &str {
        &self.game.key
    }
    pub fn iterations(&self) -> u32 {
        self.iterations
    }
    fn node_state(&self, id: usize) -> State {
        let mut state = self.nodes[id].state.clone();
        state.board = self.boards[self.nodes[id].context].clone();
        state
    }
    fn kernel(&self, context: usize) -> &Hands {
        &self.hands[self.context_kernel[context]]
    }
    fn priors(&self, p: usize) -> Vec<f64> {
        self.game.spec.ranges[p].iter().map(|r| r.weight).collect()
    }
    fn normalize_nodes(
        nodes: &[Node],
        g: &ValidatedGame,
        source: &[f64],
        out: &mut [f64],
        actor: Option<u8>,
    ) {
        for n in nodes.iter().filter(|n| {
            n.state.phase == Phase::Decision && (actor.is_none() || n.state.to_act == actor)
        }) {
            let count = n.actions.len();
            let rows = g.spec.ranges[n.state.to_act.unwrap() as usize].len();
            for h in 0..rows {
                let row = n.offset + h * count;
                let total: f64 = source[row..row + count].iter().map(|v| v.max(0.0)).sum();
                for a in 0..count {
                    out[row + a] = if total > 0.0 {
                        source[row + a].max(0.0) / total
                    } else {
                        1.0 / count as f64
                    };
                }
            }
        }
    }
    /// Bounded batch; the adapter yields between batches. Worker termination can
    /// also interrupt construction/evaluation without waiting for this method.
    pub fn step(&mut self, count: u32) -> Result<(), CoreError> {
        if count == 0
            || count > 64
            || self
                .iterations
                .checked_add(count)
                .is_none_or(|n| n > 10_000_000)
        {
            return Err(invalid(
                "iterations",
                "batch must be 1..64 and total <=10 million",
            ));
        }
        self.snapshot = None;
        let mut scratch = std::mem::take(&mut self.scratch);
        let mut value = vec![0.0; self.game.spec.ranges.iter().map(Vec::len).max().unwrap()];
        let priors = [self.priors(0), self.priors(1)];
        let ones = vec![1.0; value.len()];
        for _ in 0..count {
            for p in 0..2 {
                // The first traversal updates only seat 0's regrets. Seat 1's
                // already-normalized rows are bit-identical until its own walk;
                // neither discounting nor another check occurs between these.
                Self::normalize_nodes(
                    &self.nodes,
                    &self.game,
                    &self.regrets,
                    &mut self.policy,
                    if p == 0 { None } else { Some(0) },
                );
                self.train(
                    0,
                    p,
                    &ones[..priors[p].len()],
                    &priors[1 - p],
                    &mut value[..priors[p].len()],
                    &mut scratch,
                );
            }
            self.iterations += 1;
            let t = self.iterations as f64;
            let power = t * t.sqrt();
            let pos = power / (power + 1.0);
            let avg = (t / (t + 1.0)).powi(2);
            discount(&mut self.regrets, &mut self.average, pos, avg);
        }
        self.scratch = scratch;
        Ok(())
    }
    fn train(
        &mut self,
        id: usize,
        p: usize,
        own: &[f64],
        opponent: &[f64],
        value: &mut [f64],
        scratch: &mut [scratch::Frame],
    ) {
        let (frame, tail) = scratch.split_first_mut().expect("bounded tree depth");
        let next_own = &mut frame.own[..own.len()];
        let next_other = &mut frame.other[..opponent.len()];
        value.fill(0.0);
        // Regret uses opponent reach; averaging uses own reach. Neither alone
        // permits skipping a training subtree. Exact zeros in BOTH do: every
        // descendant contribution is zero, with no epsilon/range/action pruning.
        if own.iter().all(|w| *w == 0.0) && opponent.iter().all(|w| *w == 0.0) {
            return;
        }
        let n = &self.nodes[id];
        if n.state.phase == Phase::Chance {
            let child_value = &mut frame.children[..own.len()];
            for a in 0..n.children.len() {
                let child = self.nodes[id].children[a];
                let kernel = self.kernel(self.nodes[child].context);
                for (h, w) in own.iter().enumerate() {
                    next_own[h] = if kernel.valid[p][h] { *w } else { 0.0 };
                }
                // Exactly 45 turns / 44 rivers per compatible private deal.
                // Mask both holdings, but apply chance probability only once.
                for (h, w) in opponent.iter().enumerate() {
                    next_other[h] = if kernel.valid[1 - p][h] {
                        w / (48 - self.nodes[id].state.board.len()) as f64
                    } else {
                        0.0
                    };
                }
                self.train(child, p, next_own, next_other, child_value, tail);
                for h in 0..value.len() {
                    value[h] += child_value[h];
                }
            }
            return;
        }
        if n.state.phase != Phase::Decision {
            self.kernel(n.context).values_into(
                p,
                opponent,
                n.payoffs[p],
                n.state.phase == Phase::Showdown,
                value,
                &mut frame.masses[..own.len()],
            );
            return;
        }
        let actor = n.state.to_act.unwrap() as usize;
        let actions = n.children.len();
        let offset = n.offset;
        if actor == p {
            let children = &mut frame.children[..actions * own.len()];
            for a in 0..actions {
                for (h, w) in own.iter().enumerate() {
                    next_own[h] = w * self.policy[offset + h * actions + a];
                }
                let child = &mut children[a * own.len()..(a + 1) * own.len()];
                self.train(
                    self.nodes[id].children[a],
                    p,
                    next_own,
                    opponent,
                    child,
                    tail,
                );
                for h in 0..own.len() {
                    let sigma = self.policy[offset + h * actions + a];
                    value[h] += sigma * child[h];
                    self.average[offset + h * actions + a] += own[h] * sigma;
                }
            }
            for (a, child) in children.chunks(own.len()).enumerate() {
                for h in 0..own.len() {
                    self.regrets[offset + h * actions + a] += child[h] - value[h];
                }
            }
        } else {
            let child = &mut frame.children[..own.len()];
            for a in 0..actions {
                for (h, w) in opponent.iter().enumerate() {
                    next_other[h] = w * self.policy[offset + h * actions + a];
                }
                self.train(self.nodes[id].children[a], p, own, next_other, child, tail);
                for h in 0..own.len() {
                    value[h] += child[h];
                }
            }
        }
    }
    pub(super) fn evaluate(&self, id: usize, p: usize, opponent: &[f64]) -> Vec<f64> {
        let mut scratch = scratch::evaluation(&self.scratch);
        let mut value = vec![0.0; self.game.spec.ranges[p].len()];
        self.evaluate_into(id, p, opponent, None, &mut value, &mut scratch);
        value
    }
    fn evaluate_into(
        &self,
        id: usize,
        p: usize,
        opponent: &[f64],
        mut response: Option<&mut [f64]>,
        value: &mut [f64],
        scratch: &mut [scratch::EvalFrame],
    ) {
        let (frame, tail) = scratch.split_first_mut().expect("bounded tree depth");
        let reach = &mut frame.other[..opponent.len()];
        let child_value = &mut frame.child[..value.len()];
        let child_response = &mut frame.response[..value.len()];
        let certifying = response.is_some();
        value.fill(0.0);
        if let Some(b) = response.as_deref_mut() {
            b.fill(0.0);
        }
        if opponent.iter().all(|w| *w == 0.0) {
            return;
        }
        let n = &self.nodes[id];
        if n.state.phase == Phase::Chance {
            for &child in &n.children {
                let kernel = self.kernel(self.nodes[child].context);
                for (h, w) in opponent.iter().enumerate() {
                    reach[h] = if kernel.valid[1 - p][h] {
                        w / (48 - n.state.board.len()) as f64
                    } else {
                        0.0
                    };
                }
                self.evaluate_into(
                    child,
                    p,
                    reach,
                    if certifying {
                        Some(&mut child_response[..])
                    } else {
                        None
                    },
                    child_value,
                    tail,
                );
                for h in 0..value.len() {
                    value[h] += child_value[h];
                }
                if let Some(b) = response.as_deref_mut() {
                    for h in 0..b.len() {
                        b[h] += child_response[h];
                    }
                }
            }
            return;
        }
        if n.state.phase != Phase::Decision {
            self.kernel(n.context).values_into(
                p,
                opponent,
                n.payoffs[p],
                n.state.phase == Phase::Showdown,
                value,
                &mut frame.masses[..value.len()],
            );
            if let Some(b) = response {
                b.copy_from_slice(value);
            }
            return;
        }
        let actor = n.state.to_act.unwrap() as usize;
        let count = n.actions.len();
        if actor == p {
            if let Some(b) = response.as_deref_mut() {
                b.fill(f64::NEG_INFINITY);
            }
        }
        for (a, &child) in n.children.iter().enumerate() {
            if actor == p {
                self.evaluate_into(
                    child,
                    p,
                    opponent,
                    if certifying {
                        Some(&mut child_response[..])
                    } else {
                        None
                    },
                    child_value,
                    tail,
                );
            } else {
                for (h, w) in opponent.iter().enumerate() {
                    reach[h] = w * self.policy[n.offset + h * count + a];
                }
                self.evaluate_into(
                    child,
                    p,
                    reach,
                    if certifying {
                        Some(&mut child_response[..])
                    } else {
                        None
                    },
                    child_value,
                    tail,
                );
            }
            for h in 0..value.len() {
                value[h] += child_value[h]
                    * if actor == p {
                        self.policy[n.offset + h * count + a]
                    } else {
                        1.0
                    };
            }
            if let Some(b) = response.as_deref_mut() {
                for h in 0..b.len() {
                    if actor == p {
                        b[h] = b[h].max(child_response[h]);
                    } else {
                        b[h] += child_response[h];
                    }
                }
            }
        }
    }
    pub fn check(&mut self) -> Result<Snapshot, CoreError> {
        if self.iterations == 0 {
            return Err(invalid("unfinished", "no trained average policy exists"));
        }
        Self::normalize_nodes(
            &self.nodes,
            &self.game,
            &self.average,
            &mut self.policy,
            None,
        );
        let mut profile = [0.0; 2];
        let mut br = [0.0; 2];
        let mut residual = 0.0f64;
        for p in 0..2 {
            let prior = self.priors(p);
            let other = self.priors(1 - p);
            // Both recurrences have identical opponent reach at every leaf.
            // Share terminal kernels, but keep profile expectation and own-hand
            // information-set maximization separate, in the same sum order.
            let mut v = vec![0.0; prior.len()];
            let mut b = vec![0.0; prior.len()];
            let mut scratch = scratch::evaluation(&self.scratch);
            self.evaluate_into(0, p, &other, Some(&mut b), &mut v, &mut scratch);
            profile[p] =
                v.iter().zip(&prior).map(|(v, w)| v * w).sum::<f64>() / self.game.compatible_mass;
            br[p] =
                b.iter().zip(&prior).map(|(v, w)| v * w).sum::<f64>() / self.game.compatible_mass;
        }
        for n in self
            .nodes
            .iter()
            .filter(|n| n.state.phase == Phase::Decision)
        {
            for row in self.policy[n.offset
                ..n.offset
                    + n.actions.len()
                        * self.game.spec.ranges[n.state.to_act.unwrap() as usize].len()]
                .chunks(n.actions.len())
            {
                if row.iter().any(|p| !p.is_finite() || *p < 0.0 || *p > 1.0) {
                    return Err(invalid("numerics", "invalid frozen probability"));
                }
                residual = residual.max((row.iter().sum::<f64>() - 1.0).abs());
            }
        }
        let pot = self.game.starting_pot() as f64 / self.game.spec.units_per_bb as f64;
        let conservation = (profile.iter().sum::<f64>() - pot).abs();
        let tolerance = 1e-9
            * (1.0
                + pot
                + self.game.spec.stacks.iter().sum::<u64>() as f64
                    / self.game.spec.units_per_bb as f64);
        let gains = std::array::from_fn(|p| br[p] - profile[p]);
        if profile.iter().chain(&br).any(|v| !v.is_finite())
            || gains.iter().any(|v| *v < -tolerance)
            || conservation > tolerance
            || residual > 1e-12
        {
            return Err(invalid(
                "numerics",
                "frozen-policy response or payoff consistency failed",
            ));
        }
        let gains = gains.map(|v| v.max(0.0));
        let nash = gains.iter().sum::<f64>();
        let target = pot * self.options.target_pot_fraction;
        let algorithm = match self.game.spec.board.len() {
            3 => FLOP_ALGORITHM,
            4 => TURN_ALGORITHM,
            _ => ALGORITHM,
        };
        let mut identity = Sha256::new();
        identity.update(self.game.key.as_bytes());
        identity.update(algorithm.as_bytes());
        identity.update(self.iterations.to_le_bytes());
        for p in &self.policy {
            identity.update(p.to_le_bytes());
        }
        let snapshot = Snapshot {
            schema_version: 1,
            algorithm,
            game_key: self.game.key.clone(),
            strategy_key: format!("{:x}", identity.finalize()),
            iterations: self.iterations,
            nodes: self.nodes.len(),
            geometry_nodes: self.geometry_nodes,
            board_contexts: self.boards.len(),
            board_kernels: self.hands.len(),
            layout: "shared-betting-geometry-distinct-history-f64-v1",
            combo_action_cells: self.policy.len(),
            estimated_peak_bytes: self.estimate,
            ev_basis: "incremental-from-study-root",
            quality: Quality {
                profile_value_bb: profile,
                best_response_value_bb: br,
                response_gain_bb: gains,
                nash_conv_bb: nash,
                exploitability_bb: nash / 2.0,
                starting_pot_bb: pot,
                requested_target_bb: target,
                requested_pot_fraction: self.options.target_pot_fraction,
                attained_pot_fraction: nash / pot,
                probability_residual: residual,
                conservation_residual_bb: conservation,
                qualified: nash <= target,
            },
        };
        self.snapshot = Some(snapshot.clone());
        Ok(snapshot)
    }
    pub fn snapshot(&self) -> Option<&Snapshot> {
        self.snapshot.as_ref()
    }
    /// Exact frozen rows for independent test/audit adapters, never training state.
    pub fn policy_dump(&self) -> Result<serde_json::Value, CoreError> {
        let s = self
            .snapshot
            .as_ref()
            .ok_or_else(|| invalid("unfinished", "check the frozen average first"))?;
        Ok(
            serde_json::json!({"snapshot":s,"game":self.game.spec,"nodes":self.nodes.iter().enumerate().map(|(id,n)|{
            let rows=if let Some(p)=n.state.to_act{(0..self.game.spec.ranges[p as usize].len()).map(|h|serde_json::json!({"comboKey":self.game.spec.ranges[p as usize][h].combo_key,"probabilities":self.policy[n.offset+h*n.actions.len()..n.offset+(h+1)*n.actions.len()]})).collect::<Vec<_>>()}else{vec![]};
            serde_json::json!({"id":id,"state":self.node_state(id),"actions":n.actions,"cards":n.cards,"children":n.children,"rows":rows})
        }).collect::<Vec<_>>()}),
        )
    }
}
fn discount(regrets: &mut [f64], average: &mut [f64], positive: f64, avg: f64) {
    for r in regrets {
        *r *= if *r >= 0.0 { positive } else { 0.5 };
    }
    for a in average {
        *a *= avg;
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn dcfr_discounts_both_signs_and_average() {
        let mut r = [4.0, -4.0];
        let mut a = [2.0, 6.0];
        super::discount(&mut r, &mut a, 0.75, 0.25);
        assert_eq!(r, [3.0, -2.0]);
        assert_eq!(a, [0.5, 1.5]);
    }
    #[test]
    fn zero_reach_skip_requires_both_regret_and_averaging_contributions_to_vanish() {
        let fixtures: serde_json::Value =
            serde_json::from_str(include_str!("../../../data/postflop/reference-v1.json")).unwrap();
        let game: GameSpec =
            serde_json::from_value(fixtures["fixtures"][0]["game"].clone()).unwrap();
        for (own_zero, other_zero) in [(true, true), (true, false), (false, true)] {
            let mut solve = RiverSolve::new(game.clone(), SolveOptions::default()).unwrap();
            RiverSolve::normalize_nodes(
                &solve.nodes,
                &solve.game,
                &solve.regrets,
                &mut solve.policy,
                None,
            );
            let own = vec![if own_zero { 0.0 } else { 1.0 }; solve.game.spec.ranges[0].len()];
            let other = if other_zero {
                vec![0.0; solve.game.spec.ranges[1].len()]
            } else {
                solve.priors(1)
            };
            let mut value = vec![f64::NAN; own.len()];
            let mut scratch = std::mem::take(&mut solve.scratch);
            solve.train(0, 0, &own, &other, &mut value, &mut scratch);
            assert!(value.iter().all(|v| v.is_finite()));
            assert_eq!(solve.average.iter().any(|v| *v != 0.0), !own_zero);
            assert_eq!(solve.regrets.iter().any(|v| *v != 0.0), !other_zero);
            if other_zero {
                assert!(value.iter().all(|v| *v == 0.0));
            }
        }
    }
}
