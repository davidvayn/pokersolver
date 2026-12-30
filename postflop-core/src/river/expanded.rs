//! Exact response to a frozen policy embedded in a larger betting tree.
use super::{accumulate, action_probabilities, mask_reach, scratch, Quality, RiverSolve};
use crate::{invalid, payoff::PayoffRules, rules::Phase, CoreError};
use serde::Serialize;

/// Additional memory allowed for the browser audit on top of the two solves.
/// The actual depth and row widths are checked before allocating scratch.
pub const AUDIT_SCRATCH_BYTES: u64 = 16 * 1024 * 1024;

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ExpandedAudit {
    pub base_game_key: String,
    pub base_strategy_key: String,
    pub expanded_game_key: String,
    pub expanded_strategy_key: String,
    pub starting_pot_bb: f64,
    pub profile_value_bb: [f64; 2],
    pub restricted_best_response_value_bb: [f64; 2],
    pub expanded_best_response_value_bb: [f64; 2],
    pub restricted_nash_conv_bb: f64,
    pub expanded_nash_conv_bb: f64,
    pub expanded_exploitability_bb: f64,
    pub response_gain_bb: [f64; 2],
    pub added_response_gain_bb: [f64; 2],
    pub candidates: Vec<ExpandedCandidate>,
}

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ExpandedCandidate {
    pub path: Vec<String>,
    pub actor: u8,
    pub action_id: String,
    pub wager_target_chips: u64,
    pub gain_bb: f64,
}

struct Candidate {
    base_id: usize,
    expanded_action: usize,
    result: ExpandedCandidate,
    values: Option<Vec<f64>>,
}

impl RiverSolve {
    /// Keep the base profile on shared histories, with zero probability on all
    /// newly legal actions. After the first such deviation the continuation
    /// uses the qualified expanded policy. Each response knows its own hand
    /// and the public history, and maximizes after integrating opponent hands.
    pub fn audit_expanded(&self, expanded: &Self) -> Result<ExpandedAudit, CoreError> {
        let base_snapshot = self.qualified_snapshot()?;
        let expanded_snapshot = expanded.qualified_snapshot()?;
        let base = &self.game.spec;
        let other = &expanded.game.spec;
        let ranges_match = base.ranges.iter().zip(&other.ranges).all(|(a, b)| {
            a.len() == b.len()
                && a.iter().zip(b).all(|(a, b)| {
                    a.combo_key == b.combo_key && a.weight.to_bits() == b.weight.to_bits()
                })
        });
        match (&base.payoff, &other.payoff) {
            (PayoffRules::RakeFree, PayoffRules::RakeFree) => {}
        }
        if !ranges_match
            || base.units_per_bb != other.units_per_bb
            || base.board != other.board
            || base.pot_before_street != other.pot_before_street
            || base.stacks != other.stacks
            || base.street_bets != other.street_bets
            || base.to_act != other.to_act
            || base.acted != other.acted
            || base.last_full_raise != other.last_full_raise
            || base.raises != other.raises
            || base.betting.min_bet != other.betting.min_bet
            || self.game.compatible_mass.to_bits() != expanded.game.compatible_mass.to_bits()
        {
            return Err(invalid(
                "audit-tree",
                "expanded game must preserve the root, exact ranges, units and minimum bet",
            ));
        }

        let mut candidates = Vec::new();
        let has_additions = validate_tree(self, expanded, 0, 0, &mut Vec::new(), &mut candidates)?;
        let base_quality = &base_snapshot.quality;
        let pot = base_quality.starting_pot_bb;
        let tolerance =
            1e-9 * (1.0 + pot + base.stacks.iter().sum::<u64>() as f64 / base.units_per_bb as f64);
        let best = if has_additions {
            evaluate(self, expanded, base_quality, tolerance, &mut candidates)?
        } else {
            base_quality.best_response_value_bb
        };

        let profile = base_quality.profile_value_bb;
        let restricted = base_quality.best_response_value_bb;
        let gains = std::array::from_fn(|p| (best[p] - profile[p]).max(0.0));
        let added = std::array::from_fn(|p| best[p] - restricted[p]);
        let nash: f64 = gains.iter().sum();
        let mut candidates = candidates.into_iter().map(|c| c.result).collect::<Vec<_>>();
        if candidates
            .iter()
            .any(|c| !c.gain_bb.is_finite() || c.gain_bb > added[c.actor as usize] + tolerance)
        {
            return Err(invalid(
                "numerics",
                "individual wager gain exceeds the full expanded response",
            ));
        }
        candidates.sort_by(|a, b| {
            b.gain_bb
                .total_cmp(&a.gain_bb)
                .then_with(|| a.path.cmp(&b.path))
                .then_with(|| a.wager_target_chips.cmp(&b.wager_target_chips))
        });
        Ok(ExpandedAudit {
            base_game_key: base_snapshot.game_key.clone(),
            base_strategy_key: base_snapshot.strategy_key.clone(),
            expanded_game_key: expanded_snapshot.game_key.clone(),
            expanded_strategy_key: expanded_snapshot.strategy_key.clone(),
            starting_pot_bb: pot,
            profile_value_bb: profile,
            restricted_best_response_value_bb: restricted,
            expanded_best_response_value_bb: best,
            restricted_nash_conv_bb: base_quality.nash_conv_bb,
            expanded_nash_conv_bb: nash,
            expanded_exploitability_bb: nash / 2.0,
            response_gain_bb: gains,
            added_response_gain_bb: added,
            candidates,
        })
    }
}

fn evaluate(
    base: &RiverSolve,
    expanded: &RiverSolve,
    quality: &Quality,
    tolerance: f64,
    candidates: &mut [Candidate],
) -> Result<[f64; 2], CoreError> {
    let rows = base.game.spec.ranges.iter().map(Vec::len).max().unwrap() as u64;
    let frames = |solve: &RiverSolve, own_vectors: usize| {
        solve
            .scratch
            .iter()
            .map(move |frame| {
                let cells = frame.policy.len()
                    + frame.other.len()
                    + frame.masses.len()
                    + own_vectors * frame.own.len();
                cells as u64 * 8 + 1024
            })
            .sum::<u64>()
    };
    // Reserve room for every candidate buffer even though only check-raises
    // and the current decision's other candidates can be pending together.
    let bytes = frames(base, 3)
        + frames(expanded, 2)
        + 5 * rows * 8
        + candidates.len() as u64 * (rows * 8 + 1024)
        + 8192;
    if bytes > AUDIT_SCRATCH_BYTES {
        return Err(invalid(
            "memory-budget",
            format!("expanded response scratch projects {bytes} bytes above the {AUDIT_SCRATCH_BYTES}-byte allowance"),
        ));
    }
    let mut scratch = scratch::evaluation(&base.scratch, false)
        .into_iter()
        .map(|evaluation| Frame {
            restricted: vec![0.0; evaluation.child.len()],
            evaluation,
        })
        .collect::<Vec<_>>();
    let mut continuation = scratch::evaluation(&expanded.scratch, false);
    let priors = [base.priors(0), base.priors(1)];
    let mass = base.game.compatible_mass;
    let mut best = [0.0; 2];
    for p in 0..2 {
        let width = priors[p].len();
        let [mut profile, mut restricted, mut response] = [(); 3].map(|_| vec![0.0; width]);
        Walk {
            base,
            expanded,
            player: p,
            prior: &priors[p],
            candidates,
            continuation: &mut continuation,
        }
        .visit(
            0,
            0,
            &priors[1 - p],
            Values {
                profile: &mut profile,
                restricted: &mut restricted,
                expanded: &mut response,
            },
            &mut scratch,
        );
        let profile = mean(&priors[p], &profile, mass);
        let restricted = mean(&priors[p], &restricted, mass);
        let response = mean(&priors[p], &response, mass);
        if [profile, restricted, response]
            .iter()
            .any(|v| !v.is_finite())
            || (profile - quality.profile_value_bb[p]).abs() > tolerance
            || (restricted - quality.best_response_value_bb[p]).abs() > tolerance
            || response < restricted - tolerance
        {
            return Err(invalid(
                "numerics",
                "expanded response or restricted baseline consistency failed",
            ));
        }
        best[p] = response.max(quality.best_response_value_bb[p]);
    }
    Ok(best)
}

// Shared actions preserve their canonical order. With the same root and
// minimum bet, replaying the same wager IDs and cards yields the same state.
// Check the entire shared tree, including histories with zero policy reach.
fn validate_tree<'a>(
    base: &'a RiverSolve,
    expanded: &RiverSolve,
    base_id: usize,
    expanded_id: usize,
    path: &mut Vec<&'a str>,
    candidates: &mut Vec<Candidate>,
) -> Result<bool, CoreError> {
    let a = &base.nodes[base_id];
    let b = &expanded.nodes[expanded_id];
    if a.state.phase != b.state.phase
        || a.state.to_act != b.state.to_act
        || a.payoffs != b.payoffs
        || a.cards != b.cards
        || base.boards[a.context] != expanded.boards[b.context]
    {
        return Err(invalid("audit-tree", "shared history changed public state"));
    }
    let mut has_additions = false;
    match a.state.phase {
        Phase::Chance => {
            for (&a, &b) in a.children.iter().zip(&b.children) {
                has_additions |= validate_tree(base, expanded, a, b, path, candidates)?;
            }
        }
        Phase::Decision => {
            let rank_here = a.depth == path.len()
                && match path.as_slice() {
                    [] | ["check"] => true,
                    [wager] | ["check", wager] => wager.starts_with("wager:"),
                    _ => false,
                };
            let mut next = 0;
            for (i, action) in b.actions.iter().enumerate() {
                if let Some(shared) = a.actions.get(next).filter(|a| a.id == action.id) {
                    if a.depth < 2 {
                        path.push(&shared.id);
                    }
                    has_additions |= validate_tree(
                        base,
                        expanded,
                        a.children[next],
                        b.children[i],
                        path,
                        candidates,
                    )?;
                    if a.depth < 2 {
                        path.pop();
                    }
                    next += 1;
                } else {
                    let Some(target) = action.target else {
                        return Err(invalid(
                            "audit-tree",
                            "expanded tree changed a passive action",
                        ));
                    };
                    has_additions = true;
                    if rank_here {
                        candidates.push(Candidate {
                            base_id,
                            expanded_action: i,
                            result: ExpandedCandidate {
                                path: path.iter().map(|s| (*s).to_owned()).collect(),
                                actor: a.state.to_act.unwrap(),
                                action_id: action.id.clone(),
                                wager_target_chips: target,
                                gain_bb: 0.0,
                            },
                            values: None,
                        });
                    }
                }
            }
            if next != a.actions.len() {
                return Err(invalid(
                    "audit-tree",
                    "expanded tree is missing a base action",
                ));
            }
        }
        Phase::Fold | Phase::Showdown => {}
    }
    Ok(has_additions)
}

struct Frame {
    evaluation: scratch::EvalFrame,
    restricted: Vec<f64>,
}

struct Values<'a> {
    profile: &'a mut [f64],
    restricted: &'a mut [f64],
    expanded: &'a mut [f64],
}

impl Values<'_> {
    fn add(&mut self, child: &Values<'_>) {
        accumulate(self.profile, child.profile);
        accumulate(self.restricted, child.restricted);
        accumulate(self.expanded, child.expanded);
    }

    fn borrow(&mut self) -> Values<'_> {
        Values {
            profile: self.profile,
            restricted: self.restricted,
            expanded: self.expanded,
        }
    }
}

struct Walk<'a> {
    base: &'a RiverSolve,
    expanded: &'a RiverSolve,
    player: usize,
    prior: &'a [f64],
    candidates: &'a mut [Candidate],
    continuation: &'a mut [scratch::EvalFrame],
}

impl Walk<'_> {
    fn visit(
        &mut self,
        base_id: usize,
        expanded_id: usize,
        opponent: &[f64],
        mut out: Values<'_>,
        scratch: &mut [Frame],
    ) {
        let base = self.base;
        let expanded = self.expanded;
        let p = self.player;
        let node = &base.nodes[base_id];
        let wide = &expanded.nodes[expanded_id];
        let (frame, tail) = scratch.split_first_mut().expect("bounded tree depth");
        let width = out.profile.len();
        let masses = &mut frame.evaluation.masses;
        if matches!(node.state.phase, Phase::Fold | Phase::Showdown) {
            base.kernel(node.context).values_into(
                p,
                opponent,
                node.payoffs[p],
                node.state.phase == Phase::Showdown,
                out.profile,
                &mut masses[..width],
            );
            out.restricted.copy_from_slice(out.profile);
            out.expanded.copy_from_slice(out.profile);
            return;
        }
        out.profile.fill(0.0);
        out.restricted.fill(0.0);
        out.expanded.fill(0.0);
        if opponent.iter().all(|&w| w == 0.0) {
            return;
        }
        let reach = &mut frame.evaluation.other[..opponent.len()];
        let mut child = Values {
            profile: &mut frame.evaluation.child[..width],
            restricted: &mut frame.restricted[..width],
            expanded: &mut frame.evaluation.response[..width],
        };
        if node.state.phase == Phase::Chance {
            let denom = (48 - node.state.board.len()) as f64;
            let weighted = &mut masses[..opponent.len()];
            for (w, &r) in weighted.iter_mut().zip(opponent) {
                *w = r / denom;
            }
            for (&a, &b) in node.children.iter().zip(&wide.children) {
                mask_reach(
                    weighted,
                    &base.kernel(base.nodes[a].context).valid[1 - p],
                    reach,
                );
                self.visit(a, b, reach, child.borrow(), tail);
                out.add(&child);
            }
            return;
        }

        let actor = usize::from(node.state.to_act.unwrap());
        let own = actor == p;
        let actions = node.actions.len();
        let rows = base.game.spec.ranges[actor].len();
        let policy = &mut frame.evaluation.policy[..actions * rows];
        base.averages().policy(base_id, node, policy);
        if own {
            out.restricted.fill(f64::NEG_INFINITY);
            out.expanded.fill(f64::NEG_INFINITY);
        }
        let mut next = 0;
        for (i, action) in wide.actions.iter().enumerate() {
            let wide_child = wide.children[i];
            if node.actions.get(next).is_some_and(|a| a.id == action.id) {
                if own {
                    self.visit(
                        node.children[next],
                        wide_child,
                        opponent,
                        child.borrow(),
                        tail,
                    );
                    for ((v, &c), prob) in out
                        .profile
                        .iter_mut()
                        .zip(&*child.profile)
                        .zip(action_probabilities(policy, actions, next))
                    {
                        *v += c * prob;
                    }
                    maximize(out.restricted, child.restricted);
                    maximize(out.expanded, child.expanded);
                    if base_id == 0 && action.id == "check" {
                        // At the opponent decision after checking, a single
                        // check-raise changes only one branch of the sum.
                        for c in self
                            .candidates
                            .iter_mut()
                            .filter(|c| c.result.path.len() == 2)
                        {
                            if let Some(values) = &mut c.values {
                                accumulate(values, child.restricted);
                            }
                        }
                    }
                } else {
                    for ((r, &w), prob) in reach
                        .iter_mut()
                        .zip(opponent)
                        .zip(action_probabilities(policy, actions, next))
                    {
                        *r = w * prob;
                    }
                    self.visit(node.children[next], wide_child, reach, child.borrow(), tail);
                    out.add(&child);
                }
                next += 1;
            } else if own {
                // The opponent never takes an omitted action at a shared
                // history. A responder can enter it, after which the entire
                // continuation uses the expanded opponent's frozen rows.
                let depth = expanded.nodes[wide_child].depth;
                expanded.evaluate_into::<true>(
                    wide_child,
                    p,
                    opponent,
                    child.expanded,
                    child.profile,
                    &mut self.continuation[depth..],
                    None,
                );
                maximize(out.expanded, child.expanded);
                if node.depth <= 2 {
                    if let Some(c) = self
                        .candidates
                        .iter_mut()
                        .find(|c| c.base_id == base_id && c.expanded_action == i)
                    {
                        c.values = Some(child.expanded.to_vec());
                    }
                }
            }
        }
        if own && node.depth <= 2 {
            for c in self
                .candidates
                .iter_mut()
                .filter(|c| c.base_id == base_id || (base_id == 0 && c.result.path.len() == 2))
            {
                if c.base_id == base_id && c.result.path.len() == 2 {
                    if let Some(values) = &mut c.values {
                        for (v, &r) in values.iter_mut().zip(&*out.restricted) {
                            *v = (*v - r).max(0.0);
                        }
                    }
                } else if let Some(values) = c.values.take() {
                    // All ancestors are opponent actions, except our own
                    // check for check-raises. Compare that improved check
                    // branch against the unrestricted base choice at root.
                    c.result.gain_bb = values
                        .iter()
                        .zip(&*out.restricted)
                        .zip(self.prior)
                        .map(|((&v, &r), &w)| (v - r).max(0.0) * w)
                        .sum::<f64>()
                        / base.game.compatible_mass;
                }
            }
        }
    }
}

fn maximize(values: &mut [f64], child: &[f64]) {
    for (value, &next) in values.iter_mut().zip(child) {
        *value = value.max(next);
    }
}

fn mean(prior: &[f64], values: &[f64], mass: f64) -> f64 {
    values.iter().zip(prior).map(|(v, w)| v * w).sum::<f64>() / mass
}
