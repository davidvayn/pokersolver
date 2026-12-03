//! Complete exact-card turn/river DCFR. Each public history and private combo has its
//! own row. The average policy is frozen before evaluating or serving it.
mod kernel;
mod view;
use crate::{
    game::{GameSpec, ValidatedGame},
    invalid, payoff,
    rules::{Action, Phase, State},
    CoreError,
};
use kernel::Hands;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
pub use view::{RiverRow, RiverView};

pub const ALGORITHM: &str = "exact-river-dcfr-1.5-0-2-f64-v1";
pub const TURN_ALGORITHM: &str = "exact-turn-river-dcfr-1.5-0-2-f64-v1";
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

struct Node {
    state: State,
    actions: Vec<Action>,
    children: Vec<usize>,
    offset: usize,
    payoffs: [[f64; 3]; 2],
    context: usize,
    cards: Vec<u8>,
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
    pub combo_action_cells: usize,
    pub estimated_peak_bytes: u64,
    pub ev_basis: &'static str,
    pub quality: Quality,
}
pub struct RiverSolve {
    pub(super) game: ValidatedGame,
    nodes: Vec<Node>,
    hands: Vec<Hands>,
    regrets: Vec<f64>,
    average: Vec<f64>,
    policy: Vec<f64>,
    iterations: u32,
    estimate: u64,
    snapshot: Option<Snapshot>,
    options: SolveOptions,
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
        if !(4..=5).contains(&game.spec.board.len()) {
            return Err(invalid(
                "street",
                "complete turn/river games only; flop is not substituted",
            ));
        }
        let census = crate::memory::estimate(&game);
        // Three f64 arrays (current and frozen policy share storage). The census
        // counts only board-legal rows; the flat layout retains blocked rows too,
        // so round up by 48/46 for turn games. Include cached exact board kernels,
        // recursive scratch and adapter/serialization allowance before allocation.
        let estimate = census
            .combo_action_cells
            .checked_mul(if game.spec.board.len() == 4 { 48 } else { 46 })
            .and_then(|v| v.checked_add(45))
            .map(|v| v / 46)
            .and_then(|v| v.checked_mul(64))
            // 1024 bytes/public node covers Vec capacity growth, full State,
            // actions/edges and card storage even for one-combo ranges, where
            // spare bytes per strategy cell cannot cover public-tree metadata.
            .and_then(|v| v.checked_add(census.metadata_bytes * 8))
            .and_then(|v| {
                v.checked_add(
                    16_777_216
                        + (game.spec.ranges[0].len() + game.spec.ranges[1].len()) as u64 * 4096,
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
        let mut nodes = Vec::new();
        let mut cells = 0;
        let mut boards: Vec<Vec<u8>> = Vec::new();
        fn build(
            g: &ValidatedGame,
            s: State,
            nodes: &mut Vec<Node>,
            cells: &mut usize,
            boards: &mut Vec<Vec<u8>>,
        ) -> Result<usize, CoreError> {
            let context = match boards.iter().position(|b| *b == s.board) {
                Some(i) => i,
                None => {
                    boards.push(s.board.clone());
                    boards.len() - 1
                }
            };
            let id = nodes.len();
            let actions = s.actions(&g.spec.betting);
            let offset = *cells;
            if let Some(p) = s.to_act {
                *cells += actions.len() * g.spec.ranges[p as usize].len();
            }
            let mut payoffs = [[0.0; 3]; 2];
            if matches!(s.phase, Phase::Fold | Phase::Showdown) {
                for (k, winner) in [Some(1), None, Some(0)].into_iter().enumerate() {
                    let actual = if s.phase == Phase::Fold {
                        s.winner
                    } else {
                        winner
                    };
                    let settled = payoff::award(g, &s, actual);
                    for p in 0..2 {
                        let slot = if p == 0 { k } else { 2 - k };
                        payoffs[p][slot] = settled.net_chips[p] as f64 / g.spec.units_per_bb as f64;
                    }
                }
            }
            nodes.push(Node {
                state: s.clone(),
                actions,
                children: vec![],
                offset,
                payoffs,
                context,
                cards: vec![],
            });
            let mut children = Vec::new();
            for a in s.actions(&g.spec.betting) {
                children.push(build(
                    g,
                    s.play(&a.id, &g.spec.betting)?,
                    nodes,
                    cells,
                    boards,
                )?);
            }
            if s.phase == Phase::Chance {
                for card in 0..52u8 {
                    if s.board.contains(&card) {
                        continue;
                    }
                    let next = s.deal(card, &g.spec.betting)?;
                    if !g.has_compatible_deal(&next.board) {
                        continue;
                    }
                    nodes[id].cards.push(card);
                    children.push(build(g, next, nodes, cells, boards)?);
                }
            }
            nodes[id].children = children;
            Ok(id)
        }
        build(&game, game.root(), &mut nodes, &mut cells, &mut boards)?;
        let hands = boards.iter().map(|b| Hands::new(&game, b)).collect();
        let array = || -> Result<Vec<f64>, CoreError> {
            let mut v = Vec::new();
            v.try_reserve_exact(cells)
                .map_err(|_| invalid("allocation", "unable to allocate bounded river tables"))?;
            v.resize(cells, 0.0);
            Ok(v)
        };
        Ok(Self {
            game,
            nodes,
            hands,
            regrets: array()?,
            average: array()?,
            policy: array()?,
            iterations: 0,
            estimate,
            snapshot: None,
            options,
        })
    }
    pub fn game_key(&self) -> &str {
        &self.game.key
    }
    pub fn iterations(&self) -> u32 {
        self.iterations
    }
    fn priors(&self, p: usize) -> Vec<f64> {
        self.game.spec.ranges[p].iter().map(|r| r.weight).collect()
    }
    fn normalize_nodes(nodes: &[Node], g: &ValidatedGame, source: &[f64], out: &mut [f64]) {
        for n in nodes.iter().filter(|n| n.state.phase == Phase::Decision) {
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
        for _ in 0..count {
            for p in 0..2 {
                Self::normalize_nodes(&self.nodes, &self.game, &self.regrets, &mut self.policy);
                self.train(
                    0,
                    p,
                    &vec![1.0; self.game.spec.ranges[p].len()],
                    &self.priors(1 - p),
                );
            }
            self.iterations += 1;
            let t = self.iterations as f64;
            let power = t * t.sqrt();
            let pos = power / (power + 1.0);
            let avg = (t / (t + 1.0)).powi(2);
            discount(&mut self.regrets, &mut self.average, pos, avg);
        }
        Ok(())
    }
    fn train(&mut self, id: usize, p: usize, own: &[f64], opponent: &[f64]) -> Vec<f64> {
        let n = &self.nodes[id];
        if n.state.phase == Phase::Chance {
            let mut value = vec![0.0; own.len()];
            for a in 0..n.children.len() {
                let child = self.nodes[id].children[a];
                let kernel = &self.hands[self.nodes[child].context];
                let next_own: Vec<_> = own
                    .iter()
                    .enumerate()
                    .map(|(h, w)| if kernel.valid[p][h] { *w } else { 0.0 })
                    .collect();
                // For each compatible private deal there are exactly 44 rivers.
                // Mask both holdings, but apply chance probability only once.
                let next_other: Vec<_> = opponent
                    .iter()
                    .enumerate()
                    .map(|(h, w)| {
                        if kernel.valid[1 - p][h] {
                            w / 44.0
                        } else {
                            0.0
                        }
                    })
                    .collect();
                let v = self.train(child, p, &next_own, &next_other);
                for h in 0..value.len() {
                    value[h] += v[h];
                }
            }
            return value;
        }
        if n.state.phase != Phase::Decision {
            return self.hands[n.context].values(
                p,
                opponent,
                n.payoffs[p],
                n.state.phase == Phase::Showdown,
            );
        }
        let actor = n.state.to_act.unwrap() as usize;
        let actions = n.children.len();
        let offset = n.offset;
        let mut value = vec![0.0; own.len()];
        if actor == p {
            let mut children = Vec::with_capacity(actions);
            for a in 0..actions {
                let reach: Vec<_> = own
                    .iter()
                    .enumerate()
                    .map(|(h, w)| w * self.policy[offset + h * actions + a])
                    .collect();
                let child = self.train(self.nodes[id].children[a], p, &reach, opponent);
                for h in 0..own.len() {
                    let sigma = self.policy[offset + h * actions + a];
                    value[h] += sigma * child[h];
                    self.average[offset + h * actions + a] += own[h] * sigma;
                }
                children.push(child);
            }
            for (a, child) in children.iter().enumerate() {
                for h in 0..own.len() {
                    self.regrets[offset + h * actions + a] += child[h] - value[h];
                }
            }
        } else {
            for a in 0..actions {
                let reach: Vec<_> = opponent
                    .iter()
                    .enumerate()
                    .map(|(h, w)| w * self.policy[offset + h * actions + a])
                    .collect();
                let child = self.train(self.nodes[id].children[a], p, own, &reach);
                for h in 0..own.len() {
                    value[h] += child[h];
                }
            }
        }
        value
    }
    pub(super) fn evaluate(&self, id: usize, p: usize, opponent: &[f64], best: bool) -> Vec<f64> {
        let n = &self.nodes[id];
        if n.state.phase == Phase::Chance {
            let mut value = vec![0.0; self.game.spec.ranges[p].len()];
            for &child in &n.children {
                let kernel = &self.hands[self.nodes[child].context];
                let reach: Vec<_> = opponent
                    .iter()
                    .enumerate()
                    .map(|(h, w)| {
                        if kernel.valid[1 - p][h] {
                            w / 44.0
                        } else {
                            0.0
                        }
                    })
                    .collect();
                let v = self.evaluate(child, p, &reach, best);
                for h in 0..value.len() {
                    value[h] += v[h];
                }
            }
            return value;
        }
        if n.state.phase != Phase::Decision {
            return self.hands[n.context].values(
                p,
                opponent,
                n.payoffs[p],
                n.state.phase == Phase::Showdown,
            );
        }
        let actor = n.state.to_act.unwrap() as usize;
        let count = n.actions.len();
        let mut value = vec![
            if actor == p && best {
                f64::NEG_INFINITY
            } else {
                0.0
            };
            self.game.spec.ranges[p].len()
        ];
        for (a, &child) in n.children.iter().enumerate() {
            let reach = if actor == p {
                opponent.to_vec()
            } else {
                opponent
                    .iter()
                    .enumerate()
                    .map(|(h, w)| w * self.policy[n.offset + h * count + a])
                    .collect()
            };
            let v = self.evaluate(child, p, &reach, best);
            for h in 0..value.len() {
                if actor == p && best {
                    value[h] = value[h].max(v[h]);
                } else {
                    value[h] += v[h]
                        * if actor == p {
                            self.policy[n.offset + h * count + a]
                        } else {
                            1.0
                        };
                }
            }
        }
        value
    }
    pub fn check(&mut self) -> Result<Snapshot, CoreError> {
        if self.iterations == 0 {
            return Err(invalid("unfinished", "no trained average policy exists"));
        }
        Self::normalize_nodes(&self.nodes, &self.game, &self.average, &mut self.policy);
        let mut profile = [0.0; 2];
        let mut br = [0.0; 2];
        let mut residual = 0.0f64;
        for p in 0..2 {
            let prior = self.priors(p);
            let other = self.priors(1 - p);
            let v = self.evaluate(0, p, &other, false);
            let b = self.evaluate(0, p, &other, true);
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
        let algorithm = if self.game.spec.board.len() == 4 {
            TURN_ALGORITHM
        } else {
            ALGORITHM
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
            serde_json::json!({"id":id,"state":n.state,"actions":n.actions,"cards":n.cards,"children":n.children,"rows":rows})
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
    #[test]
    fn dcfr_discounts_both_signs_and_average() {
        let mut r = [4.0, -4.0];
        let mut a = [2.0, 6.0];
        super::discount(&mut r, &mut a, 0.75, 0.25);
        assert_eq!(r, [3.0, -2.0]);
        assert_eq!(a, [0.5, 1.5]);
    }
}
