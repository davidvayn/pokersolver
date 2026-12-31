//! Initialize an expanded game's regrets from a qualified betting subset.
use super::{policy_hash::Averages, tree::Shape, Node, RiverSolve, TrainingSchedule};
use crate::{
    invalid,
    rules::{Action, Phase},
    CoreError,
};

const PROJECTED_STRENGTH: f64 = 0.5;

impl RiverSolve {
    /// Restore signed regrets and raw average mass on matching histories.
    /// Seed new, comparable branches from the nearest ordinary opening.
    /// Strength for these new rows is measured in
    /// node-pot fractions, discounted by public-card chance. The expanded
    /// session still trains and qualifies in its own game.
    pub fn warm_start_from(&mut self, base: &Self, strength: f64) -> Result<(), CoreError> {
        if self.schedule != TrainingSchedule::WideFlopSeeded
            || self.iterations != 0
            || self.training_finished
            || self.warm_start.is_some()
        {
            return Err(invalid(
                "warm-start-state",
                "warm start requires a fresh seeded flop session",
            ));
        }
        if !base.training_finished || !base.has_warm_regrets() {
            return Err(invalid(
                "warm-start-state",
                "warm start requires a frozen source with retained expansion regrets",
            ));
        }
        let strategy_key = base.qualified_snapshot()?.strategy_key.clone();
        let units = f64::from(self.game.spec.units_per_bb);
        let max_pot = self.nodes[0].state.total_chips() as f64 / units;
        if strength <= 0.0 || !(strength * max_pot).is_finite() {
            return Err(invalid(
                "warm-start-strength",
                "invalid positive regret prior strength",
            ));
        }
        if !same_root(base, self) || !validate_subset(&base.nodes[0], &self.nodes[0])? {
            return Err(invalid(
                "warm-start-tree",
                "warm start requires matching roots and a strict expansion of the source tree",
            ));
        }

        // The widest destination frame can normalize any source node, since
        // every source action is retained and the two ranges are identical.
        let policy = &mut self
            .scratch
            .iter_mut()
            .max_by_key(|frame| frame.policy.len())
            .expect("root scratch frame")
            .policy;
        Transfer {
            source: &base.nodes,
            destination: &self.nodes,
            original: &base.average,
            saved: &base.warm_regrets,
            regrets: &mut self.regrets,
            average: &mut self.average,
            policy,
            widths: self.game.spec.ranges.each_ref().map(Vec::len),
            units,
            strength,
        }
        .shared(0, 0);
        self.warm_start = Some((strategy_key, strength));
        self.selective_warm = super::selective_warm::prepare(self, base);
        Ok(())
    }
}

fn same_root(source: &RiverSolve, destination: &RiverSolve) -> bool {
    let a = &source.game.spec;
    let b = &destination.game.spec;
    a.board == b.board
        && a.units_per_bb == b.units_per_bb
        && a.pot_before_street == b.pot_before_street
        && a.stacks == b.stacks
        && a.street_bets == b.street_bets
        && a.to_act == b.to_act
        && a.acted == b.acted
        && a.last_full_raise == b.last_full_raise
        && a.raises == b.raises
        && a.betting.min_bet == b.betting.min_bet
        && source.game.compatible_mass.to_bits() == destination.game.compatible_mass.to_bits()
        // RakeFree is the sole payoff rule. New rules must define compatibility.
        && match (&a.payoff, &b.payoff) {
            (crate::payoff::PayoffRules::RakeFree, crate::payoff::PayoffRules::RakeFree) => true,
        }
        && a.ranges.iter().zip(&b.ranges).all(|(a, b)| {
            a.len() == b.len()
                && a.iter().zip(b).all(|(a, b)| {
                    a.combo_key == b.combo_key && a.weight.to_bits() == b.weight.to_bits()
                })
        })
}

// Actions have the canonical passive prefix followed by ascending targets.
fn shared_actions<'a>(
    source: &'a Shape,
    destination: &'a Shape,
) -> impl Iterator<Item = Option<usize>> + 'a {
    let mut source = source.actions.iter().enumerate().peekable();
    destination.actions.iter().map(move |action| {
        if source.peek().is_some_and(|(_, base)| base.id == action.id) {
            source.next().map(|(index, _)| index)
        } else {
            None
        }
    })
}

// Matching actions from the same root preserve state, and matching ranges
// preserve legal public cards. Walk the card-independent shapes before writing
// any rows so validation costs only one visit per betting history.
fn validate_subset(source: &Shape, destination: &Shape) -> Result<bool, CoreError> {
    if source.state.phase != destination.state.phase {
        return Err(invalid("warm-start-tree", "shared history changed phase"));
    }
    match source.state.phase {
        Phase::Chance => validate_subset(&source.children[0], &destination.children[0]),
        Phase::Decision => {
            let mut additions = false;
            let mut matches = 0;
            for (index, shared) in shared_actions(source, destination).enumerate() {
                if let Some(shared) = shared {
                    matches += 1;
                    additions |=
                        validate_subset(&source.children[shared], &destination.children[index])?;
                } else if destination.actions[index].target.is_some() {
                    additions = true;
                } else {
                    return Err(invalid(
                        "warm-start-tree",
                        "expanded tree changed a passive action",
                    ));
                }
            }
            if matches != source.actions.len() {
                return Err(invalid(
                    "warm-start-tree",
                    "expanded tree is missing a source action",
                ));
            }
            Ok(additions)
        }
        Phase::Fold | Phase::Showdown => Ok(false),
    }
}

fn effective_all_in(node: &Node, action: &Action) -> bool {
    action.target.is_some_and(|target| {
        (0..2).any(|p| target == node.state.stacks[p] + node.state.street_bets[p])
    })
}

fn nearest_opening(source: &Node, destination: &Node, action: &Action) -> Option<usize> {
    let target = action.target?;
    if action.kind != "bet" || effective_all_in(destination, action) {
        return None;
    }
    source
        .actions
        .iter()
        .enumerate()
        .filter(|(_, candidate)| candidate.kind == "bet" && !effective_all_in(source, candidate))
        .min_by_key(|(_, candidate)| target.abs_diff(candidate.target.unwrap()))
        .map(|(index, _)| index)
}

// Off-tree branches differ in the chips invested. Borrow an ordered action
// menu only while passive actions, effective all-ins, and ordinary wager sizes
// still correspond. Otherwise the destination retains its own equity seed.
fn comparable_menu(source: &Node, destination: &Node) -> bool {
    source.actions.len() == destination.actions.len()
        && source
            .actions
            .iter()
            .zip(&destination.actions)
            .all(|(a, b)| {
                if a.kind != b.kind || a.all_in != b.all_in {
                    return false;
                }
                let (Some(a_target), Some(b_target)) = (a.target, b.target) else {
                    return true;
                };
                let all_in = effective_all_in(source, a);
                if all_in != effective_all_in(destination, b) {
                    return false;
                }
                if all_in || a_target == b_target {
                    return true;
                }
                let wager = |node: &Node, target: u64| {
                    let high = node.state.street_bets[0].max(node.state.street_bets[1]);
                    let call = high - node.state.street_bets[node.state.to_act.unwrap() as usize];
                    (
                        u128::from(target - high),
                        u128::from(node.state.pot() + call),
                    )
                };
                let (a_amount, a_pot) = wager(source, a_target);
                let (b_amount, b_pot) = wager(destination, b_target);
                let [a, b] = [a_amount * b_pot, b_amount * a_pot];
                a.max(b) * 4 <= a.min(b) * 5
            })
}

struct Transfer<'a> {
    source: &'a [Node],
    saved: &'a [f32],
    destination: &'a [Node],
    original: &'a [f64],
    regrets: &'a mut [f64],
    average: &'a mut [f64],
    policy: &'a mut [f64],
    widths: [usize; 2],
    units: f64,
    strength: f64,
}

impl Transfer<'_> {
    fn shared(&mut self, source_id: usize, destination_id: usize) {
        let source = &self.source[source_id];
        let destination = &self.destination[destination_id];
        if source.state.phase == Phase::Decision {
            self.copy_shared(source_id, destination_id);
            for (index, shared) in shared_actions(source, destination).enumerate() {
                if let Some(shared) = shared {
                    self.shared(source.children[shared], destination.children[index]);
                } else if let Some(nearest) =
                    nearest_opening(source, destination, &destination.actions[index])
                {
                    self.projected(source.children[nearest], destination.children[index]);
                }
            }
        } else if source.state.phase == Phase::Chance {
            debug_assert_eq!(source.cards, destination.cards);
            for (&source, &destination) in source.children.iter().zip(&destination.children) {
                self.shared(source, destination);
            }
        }
    }

    fn copy_shared(&mut self, source_id: usize, destination_id: usize) {
        let source = &self.source[source_id];
        let destination = &self.destination[destination_id];
        let from = source.actions.len();
        let to = destination.actions.len();
        let width = self.widths[destination.state.to_act.unwrap() as usize];
        let cells = source.offset..source.offset + width * from;
        let previous = &self.original[cells.clone()];
        let signed = &self.saved[cells];
        let targets = destination.offset..destination.offset + width * to;
        let rows = &mut self.average[targets.clone()];
        let regrets = &mut self.regrets[targets];
        if from == to {
            rows.copy_from_slice(previous);
            for (out, &v) in regrets.iter_mut().zip(signed) {
                *out = f64::from(v);
            }
            return;
        }
        // Start the added wager at zero mass. Full-tree updates still
        // evaluate it for every hand and can give it positive regret.
        regrets.fill(0.0);
        for (dst, src) in shared_actions(source, destination).enumerate() {
            if let Some(src) = src {
                for hand in 0..width {
                    rows[hand * to + dst] = previous[hand * from + src];
                    regrets[hand * to + dst] = f64::from(signed[hand * from + src]);
                }
            }
        }
    }

    fn projected(&mut self, source_id: usize, destination_id: usize) {
        let source = &self.source[source_id];
        let destination = &self.destination[destination_id];
        if source.state.phase != destination.state.phase
            || source.state.to_act != destination.state.to_act
        {
            return;
        }
        match source.state.phase {
            Phase::Decision => {
                if !comparable_menu(source, destination) {
                    return;
                }
                let width = self.widths[destination.state.to_act.unwrap() as usize];
                let count = destination.actions.len() * width;
                let policy = &mut self.policy[..count];
                Averages::Dense(self.original).policy(source_id, source, policy);
                let chance = [1.0, 45.0, 45.0 * 44.0][destination.state.board.len() - 3];
                let scale = (destination.state.pot() as f64 / self.units / chance)
                    * (self.strength * PROJECTED_STRENGTH);
                let cells = destination.offset..destination.offset + count;
                for (regret, &probability) in self.regrets[cells].iter_mut().zip(policy.iter()) {
                    *regret = scale * probability;
                }
            }
            Phase::Chance => debug_assert_eq!(source.cards, destination.cards),
            Phase::Fold | Phase::Showdown => return,
        }
        for (&source, &destination) in source.children.iter().zip(&destination.children) {
            self.projected(source, destination);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{river::SolveOptions, rules::Size, GameSpec};

    fn fixture() -> GameSpec {
        let fixtures: serde_json::Value =
            serde_json::from_str(include_str!("../../../data/postflop/reference-v1.json")).unwrap();
        let mut game: GameSpec =
            serde_json::from_value(fixtures["fixtures"][0]["game"].clone()).unwrap();
        game.board.truncate(3);
        game.betting.include_all_in = false;
        game.betting.max_raises = Some(0);
        for street in &mut game.betting.streets {
            street.bets.iter_mut().for_each(Vec::clear);
        }
        game.betting.streets[0].bets[0] = vec![Size::To { chips: 5000 }, Size::To { chips: 9000 }];
        game.betting.streets[1].bets[0] = vec![Size::Pot { basis_points: 5000 }];
        game
    }

    fn session(game: GameSpec) -> RiverSolve {
        RiverSolve::with_schedule(
            game,
            SolveOptions {
                target_pot_fraction: 0.02,
                ..SolveOptions::default()
            },
            TrainingSchedule::WideFlopSeeded,
        )
        .unwrap()
    }

    fn finish(solve: &mut RiverSolve) {
        for _ in 0..8 {
            solve.step(16).unwrap();
            if solve.check().unwrap().quality.qualified {
                solve.freeze_for_expansion().unwrap();
                return;
            }
        }
        panic!("test source did not qualify");
    }

    fn action(solve: &RiverSolve, node: usize, id: &str) -> usize {
        let node = &solve.nodes[node];
        let index = node
            .actions
            .iter()
            .position(|action| action.id == id)
            .unwrap();
        node.children[index]
    }

    fn close_row(actual: &[f64], expected: &[f64]) {
        assert_eq!(actual.len(), expected.len());
        for (&actual, &expected) in actual.iter().zip(expected) {
            assert!((actual - expected).abs() < 1e-13, "{actual} != {expected}");
        }
    }

    #[test]
    fn transfers_shared_averages_and_projects_added_wager_and_call() {
        let game = fixture();
        let mut base = session(game.clone());
        finish(&mut base);
        assert!(base.regrets.is_empty());

        let mut expanded = game;
        expanded.betting.streets[0].bets[0].push(Size::To { chips: 6000 });
        let mut expanded = session(expanded);
        let strength = 0.18;
        expanded.warm_start_from(&base, strength).unwrap();
        assert_eq!(expanded.iterations, 0);
        assert!(expanded.qualified_snapshot().is_err());
        assert_eq!(
            expanded.warm_start,
            Some((
                base.qualified_snapshot().unwrap().strategy_key.clone(),
                strength
            )),
        );
        assert_eq!(
            &expanded.average[..4],
            &[base.average[0], base.average[1], 0.0, base.average[2]]
        );
        assert!(base.has_warm_regrets());
        let old = &base.warm_regrets;
        assert_eq!(
            &expanded.regrets[..4],
            &[f64::from(old[0]), f64::from(old[1]), 0.0, f64::from(old[2])]
        );

        let source = action(&base, 0, "wager:5000");
        let added = action(&expanded, 0, "wager:6000");
        let source_chance = action(&base, source, "call");
        let added_chance = action(&expanded, added, "call");
        let source_turn = base.nodes[source_chance].children[0];
        let added_turn = expanded.nodes[added_chance].children[0];
        assert_eq!(base.nodes[source_turn].actions[1].target, Some(10000));
        assert_eq!(expanded.nodes[added_turn].actions[1].target, Some(11000));
        for (source, added, chance) in [(source, added, 1.0), (source_turn, added_turn, 45.0)] {
            let node = &expanded.nodes[added];
            let scale = node.state.pot() as f64 / 1000.0 / chance * strength * PROJECTED_STRENGTH;
            let policy = base.average_policy(source);
            let expected: Vec<_> = policy.iter().map(|p| p * scale).collect();
            let cells = node.offset..node.offset + expected.len();
            close_row(&expanded.regrets[cells.clone()], &expected);
            assert!(expanded.average[cells].iter().all(|&mass| mass == 0.0));
        }

        let regrets = expanded.regrets.clone();
        let average = expanded.average.clone();
        assert_eq!(
            expanded.warm_start_from(&base, strength).unwrap_err().code,
            "warm-start-state"
        );
        assert_eq!(expanded.regrets, regrets);
        assert_eq!(expanded.average, average);
        expanded.step(1).unwrap();
    }

    #[test]
    fn rejects_unfinished_incompatible_and_already_trained_sessions() {
        let game = fixture();
        let mut base = session(game.clone());
        let mut changed = game.clone();
        changed.betting.streets[0].bets[0] =
            vec![Size::To { chips: 9000 }, Size::To { chips: 6000 }];
        let mut replacement = session(changed);
        let initial = replacement.regrets.clone();
        assert_eq!(
            replacement.warm_start_from(&base, 0.18).unwrap_err().code,
            "warm-start-state"
        );
        finish(&mut base);
        assert_eq!(
            replacement
                .warm_start_from(&base, f64::NAN)
                .unwrap_err()
                .code,
            "warm-start-strength"
        );
        assert_eq!(
            replacement.warm_start_from(&base, 0.18).unwrap_err().code,
            "warm-start-tree"
        );
        assert_eq!(replacement.regrets, initial);
        assert!(replacement.average.iter().all(|&mass| mass == 0.0));
        assert!(replacement.warm_start.is_none());

        let mut expanded = game;
        expanded.betting.streets[0].bets[0].push(Size::To { chips: 6000 });
        let mut wrong_root = expanded.clone();
        wrong_root.pot_before_street += 100;
        let mut wrong_root = session(wrong_root);
        assert_eq!(
            wrong_root.warm_start_from(&base, 0.18).unwrap_err().code,
            "warm-start-tree"
        );
        let mut trained = session(expanded.clone());
        trained.step(1).unwrap();
        assert_eq!(
            trained.warm_start_from(&base, 0.18).unwrap_err().code,
            "warm-start-state"
        );
        let key = base.qualified_snapshot().unwrap().strategy_key.clone();
        base.release_warm_regrets();
        assert!(!base.has_warm_regrets());
        assert_eq!(
            session(expanded)
                .warm_start_from(&base, 0.18)
                .unwrap_err()
                .code,
            "warm-start-state"
        );
        assert!(base.view(&key, &[]).is_ok());
    }
}
