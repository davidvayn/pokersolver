//! Independent pairwise evaluator for frozen exact-card betting menus.
use postflop_core::{
    cards::{all_combos, Combo},
    evaluator::evaluate,
    rules::{Phase, State},
    ValidatedGame,
};
use serde::{Deserialize, Serialize};
use std::{cmp::Ordering, collections::BTreeMap};

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
pub(super) struct Dump {
    pub nodes: Vec<DumpNode>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
pub(super) struct DumpNode {
    pub id: usize,
    pub state: serde_json::Value,
    pub actions: Vec<DumpAction>,
    pub cards: Vec<u8>,
    pub children: Vec<usize>,
    pub rows: Vec<DumpRow>,
}

#[derive(Deserialize)]
pub(super) struct DumpAction {
    pub id: String,
    pub target: Option<u64>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
pub(super) struct DumpRow {
    pub combo_key: u16,
    pub probabilities: Vec<f64>,
}

pub(super) struct Node {
    state: State,
    actions: Vec<String>,
    children: Vec<Node>,
    policy: Vec<f64>,
}

type Result<T> = std::result::Result<T, String>;

impl Node {
    pub(super) fn import(game: &ValidatedGame, dump: Dump) -> Result<Self> {
        fn load(
            game: &ValidatedGame,
            state: State,
            dump: &[DumpNode],
            visited: &mut [bool],
            id: usize,
        ) -> Result<Node> {
            let node = dump.get(id).ok_or("invalid child index")?;
            if node.id != id || std::mem::replace(&mut visited[id], true) {
                return Err("missing or repeated frozen policy history".into());
            }
            if node.state != serde_json::to_value(&state).map_err(|e| e.to_string())? {
                return Err(
                    "frozen public state differs from independently replayed history".into(),
                );
            }
            let legal = state.actions(&game.spec.betting);
            if node.actions.len() != legal.len()
                || node
                    .actions
                    .iter()
                    .zip(&legal)
                    .any(|(a, b)| a.id != b.id || a.target != b.target)
            {
                return Err("frozen action IDs or wager targets differ from replay".into());
            }
            let mut next = Vec::new();
            if state.phase == Phase::Chance {
                let cards = (0..52)
                    .filter(|card| !state.board.contains(card))
                    .filter_map(|card| {
                        let dealt = state
                            .deal(card, &game.spec.betting)
                            .expect("legal public card");
                        game.has_compatible_deal(&dealt.board)
                            .then_some((card, dealt))
                    })
                    .collect::<Vec<_>>();
                if node
                    .cards
                    .iter()
                    .copied()
                    .ne(cards.iter().map(|(card, _)| *card))
                {
                    return Err("frozen chance support differs from compatible public cards".into());
                }
                next.extend(cards.into_iter().map(|(_, s)| s));
            } else {
                if !node.cards.is_empty() {
                    return Err("unexpected chance cards at a nonchance node".into());
                }
                for action in &legal {
                    next.push(
                        state
                            .play(&action.id, &game.spec.betting)
                            .map_err(|e| e.to_string())?,
                    );
                }
            }
            if next.len() != node.children.len() {
                return Err("frozen transition count differs from replay".into());
            }
            let mut policy = Vec::new();
            if let Some(seat) = state.to_act {
                let range = &game.spec.ranges[seat as usize];
                if range.len() != node.rows.len() {
                    return Err("frozen policy omits private rows".into());
                }
                for (hand, row) in range.iter().zip(&node.rows) {
                    if row.combo_key != hand.combo_key || row.probabilities.len() != legal.len() {
                        return Err("frozen private row or action width mismatch".into());
                    }
                    validate_row(&row.probabilities)?;
                    policy.extend(&row.probabilities);
                }
            } else if !node.rows.is_empty() {
                return Err("unexpected policy at a nondecision node".into());
            }
            let children = next
                .into_iter()
                .zip(&node.children)
                .map(|(state, &id)| load(game, state, dump, visited, id))
                .collect::<Result<Vec<_>>>()?;
            Ok(Node {
                state,
                actions: legal.into_iter().map(|a| a.id).collect(),
                policy,
                children,
            })
        }
        let mut visited = vec![false; dump.nodes.len()];
        let root = load(game, game.root(), &dump.nodes, &mut visited, 0)?;
        if visited.contains(&false) {
            return Err("unreferenced frozen policy history".into());
        }
        Ok(root)
    }
}

fn validate_row(row: &[f64]) -> Result<f64> {
    let residual = (row.iter().sum::<f64>() - 1.0).abs();
    if row
        .iter()
        .any(|p| !p.is_finite() || !(0.0..=1.0).contains(p))
        || residual > 1e-12
    {
        return Err("invalid frozen probabilities".into());
    }
    Ok(residual)
}

#[derive(Clone, Copy)]
pub(super) enum OffTree {
    LargerControl,
    CheckCall,
    #[cfg(test)]
    CheckFold,
}

impl OffTree {
    fn passive(&self, actions: &[String]) -> Option<usize> {
        let preferred = match self {
            Self::LargerControl => return None,
            Self::CheckCall => "call",
            #[cfg(test)]
            Self::CheckFold => "fold",
        };
        Some(
            actions
                .iter()
                .position(|id| id == "check" || id == preferred)
                .expect("legal passive response"),
        )
    }
}

#[derive(Clone, Copy)]
struct Deal {
    hands: [usize; 2],
    blockers: u64,
    weight: f64,
}

type ByHand = [Vec<f64>; 2];

struct Values {
    profile: ByHand,
    expanded: ByHand,
    restricted: ByHand,
}

impl Values {
    fn new(counts: [usize; 2]) -> Self {
        let zero = || counts.map(|n| vec![0.0; n]);
        Self {
            profile: zero(),
            expanded: zero(),
            restricted: zero(),
        }
    }
}

#[derive(Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub(super) struct Quality {
    pub profile_value_bb: [f64; 2],
    pub best_response_value_bb: [f64; 2],
    pub response_gain_bb: [f64; 2],
    pub response_gain_percent_pot: [f64; 2],
    pub nash_conv_bb: f64,
    pub nash_conv_percent_pot: f64,
    pub exploitability_bb: f64,
    pub exploitability_percent_pot: f64,
    pub probability_residual: f64,
    pub conservation_residual_bb: f64,
    pub starting_pot_bb: f64,
    pub standard_pass: bool,
    pub quick_pass: bool,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
pub(super) struct OmittedWitness {
    pub board: Vec<u8>,
    pub events: Vec<String>,
    pub actor: u8,
    pub wager_target_chips: u64,
}

#[derive(Default, Serialize)]
#[serde(rename_all = "camelCase")]
pub(super) struct Mapping {
    shared_decision_histories: usize,
    off_tree_decision_histories: usize,
    added_actions_by_seat: [usize; 2],
    witness_count_by_street_and_seat: BTreeMap<String, usize>,
    omitted_action_witnesses: Vec<OmittedWitness>,
    #[serde(skip)]
    probability_residual: f64,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
pub(super) struct Evaluation {
    pub expanded: Quality,
    pub restricted: Quality,
    pub added_response_gain_bb: [f64; 2],
    pub added_response_gain_percent_pot: [f64; 2],
    pub added_nash_conv_bb: f64,
    pub added_nash_conv_percent_pot: f64,
    pub compatible_private_deals: usize,
    pub mapping: Mapping,
}

fn mask(cards: &[u8]) -> u64 {
    cards.iter().fold(0, |m, &card| m | (1 << card))
}

struct Pairwise<'a> {
    game: &'a ValidatedGame,
    counts: [usize; 2],
    holes: [Vec<Combo>; 2],
    deals: Vec<Deal>,
    off_tree: OffTree,
    mapping: Mapping,
}

impl Pairwise<'_> {
    fn walk(
        &mut self,
        node: &Node,
        source: Option<&Node>,
        reach: &ByHand,
        path: &mut Vec<String>,
    ) -> Result<Values> {
        let mut out = Values::new(self.counts);
        if let Some(source) = source {
            if source.state.phase != node.state.phase
                || source.state.board != node.state.board
                || source.state.to_act != node.state.to_act
                || source.state.stacks != node.state.stacks
                || source.state.street_bets != node.state.street_bets
                || source.state.pot_before_street != node.state.pot_before_street
                || source.state.winner != node.state.winner
            {
                return Err("mapped action history changed public state".into());
            }
        }
        match node.state.phase {
            Phase::Fold | Phase::Showdown => {
                self.settle(node, reach, &mut out.profile);
                out.expanded.clone_from(&out.profile);
                out.restricted.clone_from(&out.profile);
            }
            Phase::Chance => {
                if source.is_some_and(|s| {
                    s.children.len() != node.children.len()
                        || s.children
                            .iter()
                            .zip(&node.children)
                            .any(|(a, b)| a.state.board != b.state.board)
                }) {
                    return Err("mapped history changed compatible chance outcomes".into());
                }
                // Each exact private deal has this many legal unseen cards.
                // Systematically blocked cards contribute zero at the leaves.
                let weight = 1.0 / (48 - node.state.board.len()) as f64;
                for (i, child) in node.children.iter().enumerate() {
                    path.push(format!("card:{}", child.state.board.last().unwrap()));
                    let value = self.walk(child, source.map(|s| &s.children[i]), reach, path)?;
                    path.pop();
                    for p in 0..2 {
                        for h in 0..self.counts[p] {
                            out.profile[p][h] += weight * value.profile[p][h];
                            out.expanded[p][h] += weight * value.expanded[p][h];
                            out.restricted[p][h] += weight * value.restricted[p][h];
                        }
                    }
                }
            }
            Phase::Decision => {
                let p = usize::from(node.state.to_act.unwrap());
                let opponent = 1 - p;
                let width = node.actions.len();
                let passive = self.off_tree.passive(&node.actions);
                if let Some(source) = source {
                    if source.actions.iter().any(|a| !node.actions.contains(a)) {
                        return Err(format!(
                            "common tree is missing a candidate action after {path:?}"
                        ));
                    }
                    self.mapping.shared_decision_histories += 1;
                } else {
                    self.mapping.off_tree_decision_histories += 1;
                }
                out.expanded[p].fill(f64::NEG_INFINITY);
                out.restricted[p].fill(f64::NEG_INFINITY);
                let source_actions: Vec<_> = node
                    .actions
                    .iter()
                    .map(|id| source.and_then(|s| s.actions.iter().position(|a| a == id)))
                    .collect();
                let probabilities = |h: usize, a: usize| {
                    if let Some(source) = source {
                        source_actions[a]
                            .map_or(0.0, |i| source.policy[h * source.actions.len() + i])
                    } else if let Some(passive) = passive {
                        if a == passive {
                            1.0
                        } else {
                            0.0
                        }
                    } else {
                        node.policy[h * width + a]
                    }
                };
                for h in 0..self.counts[p] {
                    let row = (0..width).map(|a| probabilities(h, a)).collect::<Vec<_>>();
                    self.mapping.probability_residual =
                        self.mapping.probability_residual.max(validate_row(&row)?);
                }
                for (a, (id, child)) in node.actions.iter().zip(&node.children).enumerate() {
                    let source_child = source_actions[a].map(|i| &source.unwrap().children[i]);
                    let allowed = source.is_none() || source_child.is_some();
                    if !allowed {
                        self.mapping.added_actions_by_seat[p] += 1;
                        let target = id
                            .strip_prefix("wager:")
                            .and_then(|w| w.parse().ok())
                            .ok_or("an omitted action is not an actual wager")?;
                        let street = ["flop", "turn", "river"][node.state.board.len() - 3];
                        *self
                            .mapping
                            .witness_count_by_street_and_seat
                            .entry(format!("{street}-seat-{p}"))
                            .or_insert(0) += 1;
                        if self.mapping.omitted_action_witnesses.len() < 12 {
                            self.mapping.omitted_action_witnesses.push(OmittedWitness {
                                board: node.state.board.clone(),
                                events: path.clone(),
                                actor: p as u8,
                                wager_target_chips: target,
                            });
                        }
                    }
                    let mut next_reach = reach.clone();
                    for h in 0..self.counts[p] {
                        next_reach[p][h] *= probabilities(h, a);
                    }
                    path.push(id.clone());
                    let value = self.walk(child, source_child, &next_reach, path)?;
                    path.pop();
                    // Own reach never gates counterfactual values or the best-response maximum.
                    for h in 0..self.counts[p] {
                        out.profile[p][h] += probabilities(h, a) * value.profile[p][h];
                        out.expanded[p][h] = out.expanded[p][h].max(value.expanded[p][h]);
                        if allowed {
                            out.restricted[p][h] = out.restricted[p][h].max(value.restricted[p][h]);
                        }
                    }
                    for h in 0..self.counts[opponent] {
                        out.profile[opponent][h] += value.profile[opponent][h];
                        out.expanded[opponent][h] += value.expanded[opponent][h];
                        out.restricted[opponent][h] += value.restricted[opponent][h];
                    }
                }
            }
        }
        Ok(out)
    }

    fn settle(&self, node: &Node, reach: &ByHand, values: &mut ByHand) {
        let state = &node.state;
        let public = mask(&state.board);
        let matched = state.street_bets[0].min(state.street_bets[1]);
        let contested = state.pot_before_street + 2 * matched;
        let net = |award: [u64; 2]| -> [f64; 2] {
            std::array::from_fn(|p| {
                let final_stack = state.stacks[p] + (state.street_bets[p] - matched) + award[p];
                (final_stack as i64 - self.game.spec.stacks[p] as i64) as f64
                    / f64::from(self.game.spec.units_per_bb)
            })
        };
        let payouts = [
            net([0, contested]),
            net([contested - contested / 2, contested / 2]),
            net([contested, 0]),
        ];
        let ranks = (state.phase == Phase::Showdown).then(|| {
            self.holes.each_ref().map(|hands| {
                hands
                    .iter()
                    .map(|hand| {
                        (mask(&hand.cards()) & public == 0).then(|| {
                            let mut cards = [0; 7];
                            cards[..5].copy_from_slice(&state.board);
                            cards[5..].copy_from_slice(&hand.cards());
                            evaluate(&cards)
                        })
                    })
                    .collect::<Vec<_>>()
            })
        });
        for deal in &self.deals {
            if deal.blockers & public != 0 {
                continue;
            }
            let [i, j] = deal.hands;
            let value = if let Some(ranks) = &ranks {
                match ranks[0][i].unwrap().cmp(&ranks[1][j].unwrap()) {
                    Ordering::Less => payouts[0],
                    Ordering::Equal => payouts[1],
                    Ordering::Greater => payouts[2],
                }
            } else if state.winner == Some(0) {
                payouts[2]
            } else {
                payouts[0]
            };
            values[0][i] += deal.weight * reach[1][j] * value[0];
            values[1][j] += deal.weight * reach[0][i] * value[1];
        }
    }
}

impl Quality {
    fn new(pot: f64, profile: [f64; 2], best: [f64; 2], probability_residual: f64) -> Result<Self> {
        let conservation = (profile.iter().sum::<f64>() - pot).abs();
        let gains = std::array::from_fn(|p| best[p] - profile[p]);
        let tolerance = 1e-9 * (1.0 + pot + profile.iter().map(|v| v.abs()).sum::<f64>());
        if conservation > tolerance || gains.iter().any(|g| !g.is_finite() || *g < -tolerance) {
            return Err(format!(
                "frozen policy fails payoff checks: conservation={conservation}, gains={gains:?}"
            ));
        }
        let response_gain_bb = gains.map(|g| g.max(0.0));
        let nash: f64 = response_gain_bb.iter().sum();
        Ok(Self {
            profile_value_bb: profile,
            best_response_value_bb: best,
            response_gain_bb,
            response_gain_percent_pot: response_gain_bb.map(|g| 100.0 * g / pot),
            nash_conv_bb: nash,
            nash_conv_percent_pot: 100.0 * nash / pot,
            exploitability_bb: nash / 2.0,
            exploitability_percent_pot: 50.0 * nash / pot,
            probability_residual,
            conservation_residual_bb: conservation,
            starting_pot_bb: pot,
            standard_pass: nash <= 0.005 * pot,
            quick_pass: nash <= 0.02 * pot,
        })
    }
}

pub(super) fn evaluate_policy(
    game: &ValidatedGame,
    expanded: &Node,
    candidate: &Node,
    off_tree: OffTree,
) -> Result<Evaluation> {
    let all = all_combos();
    let counts = game.spec.ranges.each_ref().map(Vec::len);
    let holes = game.spec.ranges.each_ref().map(|r| {
        r.iter()
            .map(|h| all[h.combo_key as usize])
            .collect::<Vec<_>>()
    });
    let mut deals = Vec::new();
    for (i, a) in holes[0].iter().enumerate() {
        for (j, b) in holes[1].iter().enumerate() {
            if !a.overlaps(*b) {
                let weight = game.spec.ranges[0][i].weight * game.spec.ranges[1][j].weight
                    / game.compatible_mass;
                deals.push(Deal {
                    hands: [i, j],
                    blockers: mask(&a.cards()) | mask(&b.cards()),
                    weight,
                });
            }
        }
    }
    let mut evaluator = Pairwise {
        game,
        counts,
        holes,
        deals,
        off_tree,
        mapping: Mapping::default(),
    };
    let values = evaluator.walk(
        expanded,
        Some(candidate),
        &counts.map(|n| vec![1.0; n]),
        &mut Vec::new(),
    )?;
    let pot = game.starting_pot() as f64 / f64::from(game.spec.units_per_bb);
    let sum = |v: &ByHand| v.each_ref().map(|row| row.iter().sum::<f64>());
    let profile = sum(&values.profile);
    let expanded = Quality::new(
        pot,
        profile,
        sum(&values.expanded),
        evaluator.mapping.probability_residual,
    )?;
    let restricted = Quality::new(
        pot,
        profile,
        sum(&values.restricted),
        evaluator.mapping.probability_residual,
    )?;
    let added_response_gain_bb =
        std::array::from_fn(|p| expanded.response_gain_bb[p] - restricted.response_gain_bb[p]);
    if added_response_gain_bb
        .iter()
        .any(|g| *g < -1e-9 * (1.0 + pot))
    {
        return Err("expanding the permitted response set reduced its value".into());
    }
    let added_response_gain_bb = added_response_gain_bb.map(|g| g.max(0.0));
    let added_nash_conv_bb = added_response_gain_bb.iter().sum();
    Ok(Evaluation {
        expanded,
        restricted,
        added_response_gain_bb,
        added_response_gain_percent_pot: added_response_gain_bb.map(|g| 100.0 * g / pot),
        added_nash_conv_bb,
        added_nash_conv_percent_pot: 100.0 * added_nash_conv_bb / pot,
        compatible_private_deals: evaluator.deals.len(),
        mapping: evaluator.mapping,
    })
}

#[cfg(test)]
#[path = "menu_response_tests.rs"]
mod tests;
