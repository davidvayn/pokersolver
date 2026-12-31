//! Train the two new opening-bet defenses while the shared profile stays frozen.
use super::{scratch, Discount, Node, RiverSolve};

pub(super) struct SelectiveWarm {
    branches: [Branch; 2],
    priors: [Vec<f64>; 2],
}

// A small forced entry keeps the defender training against every hand
// even after the virtual bettor would always choose its outside option.
const ENTRY_FLOOR: f64 = 0.05;

struct Branch {
    root: usize,
    defender_own: Vec<f64>,
    defender_opponent: Vec<f64>,
    outside: Vec<f64>,
    regrets: Vec<f64>,
    entry: Vec<f64>,
    value: Vec<f64>,
}

fn new_opening(base: &Node, expanded: &Node) -> Option<usize> {
    if expanded.actions.len() != base.actions.len() + 1 {
        return None;
    }
    let mut old = base.actions.iter().peekable();
    let mut opening = None;
    for (action, &child) in expanded.actions.iter().zip(&expanded.children) {
        if old.peek().is_some_and(|shared| shared.id == action.id) {
            old.next();
        } else if opening.is_none()
            && action.kind == "bet"
            && action
                .target
                .is_some_and(|target| target < *expanded.state.stacks.iter().min().unwrap())
        {
            opening = Some(child);
        } else {
            return None;
        }
    }
    if old.next().is_some() {
        return None;
    }
    opening
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{river::SolveOptions, rules::Size, GameSpec};

    #[test]
    fn selective_updates_leave_the_shared_profile_frozen() {
        let fixtures: serde_json::Value = serde_json::from_str(include_str!(
            "../../../data/postflop/dcfr-wide-2026-12-19.json"
        ))
        .unwrap();
        let mut game: GameSpec =
            serde_json::from_value(fixtures["fixtures"]["64"].clone()).unwrap();
        for range in &mut game.ranges {
            range.truncate(2);
        }
        game.betting.include_all_in = false;
        for grid in &mut game.betting.streets {
            grid.bets = [Vec::new(), Vec::new()];
        }
        let mut base = RiverSolve::with_schedule(
            game.clone(),
            SolveOptions::default(),
            crate::river::TrainingSchedule::WideFlopSeeded,
        )
        .unwrap();
        base.step(1).unwrap();
        assert!(base.check().unwrap().quality.qualified);
        base.freeze_for_expansion().unwrap();

        for bets in &mut game.betting.streets[0].bets {
            bets.push(Size::To { chips: 3_000 });
        }
        let mut target = RiverSolve::with_schedule(
            game,
            SolveOptions::default(),
            crate::river::TrainingSchedule::WideFlopSeeded,
        )
        .unwrap();
        target.warm_start_from(&base, 0.18).unwrap();
        let branches = &target.selective_warm.as_ref().unwrap().branches;
        let roots = [branches[0].root, branches[1].root];
        let averages = target.average.clone();
        let regrets = target.regrets.clone();
        let mut frames = std::mem::take(&mut target.scratch);
        assert!(target.selective_warm_step(
            &mut frames,
            Discount {
                positive: 0.5,
                negative: 0.9,
                average: 0.0625,
            },
        ));
        target.scratch = frames;

        let ranges = roots.map(|id| target.nodes[id].offset..target.nodes[id].end_offset);
        for range in &ranges {
            assert!(target.average[range.clone()].iter().any(|&mass| mass > 0.0));
        }
        for cell in 0..target.average.len() {
            if ranges.iter().all(|range| !range.contains(&cell)) {
                assert_eq!(target.average[cell].to_bits(), averages[cell].to_bits());
                assert_eq!(target.regrets[cell].to_bits(), regrets[cell].to_bits());
            }
        }
    }
}

fn check_child(node: &Node) -> Option<(usize, usize)> {
    node.actions
        .iter()
        .position(|a| a.id == "check")
        .map(|action| (action, node.children[action]))
}

pub(super) fn prepare(target: &mut RiverSolve, base: &RiverSolve) -> Option<SelectiveWarm> {
    let game = &base.game.spec;
    let grid = &target.game.spec.betting;
    // The warm transfer already checked equal roots and that all shared
    // actions remain legal. Here enforce that the only changes are the two
    // opening bets, each at that seat's first action.
    if target.warm_start.is_none()
        || game.board.len() != 3
        || game.to_act != 0
        || game.acted != [false; 2]
        || game.street_bets != [0; 2]
        || game.betting.max_raises != Some(0)
        || grid.max_raises != Some(0)
        || game.betting.include_all_in != grid.include_all_in
        || game.betting.streets[1..]
            .iter()
            .zip(&grid.streets[1..])
            .any(|(a, b)| a.bets != b.bets || a.raises != b.raises)
    {
        return None;
    }
    let (check, base_checked) = check_child(&base.nodes[0])?;
    let (_, target_checked) = check_child(&target.nodes[0])?;
    let roots = [
        new_opening(&base.nodes[0], &target.nodes[0])?,
        new_opening(&base.nodes[base_checked], &target.nodes[target_checked])?,
    ];
    let priors = [base.priors(0), base.priors(1)];
    let flop_actions = base.nodes[0].actions.len();
    let check_reach = base
        .average_policy(0)
        .into_iter()
        .skip(check)
        .step_by(flop_actions)
        .collect();
    // Matching depths and a strict superset of actions make the new session's
    // per-lane buffers large enough to evaluate the frozen original strategy.
    // The coordinator needs chance outputs sized for all children.
    let threaded = !target.parallel_scratch.is_empty()
        && !base.parallel_scratch.is_empty()
        && target.scratch.len() == base.scratch.len();
    let mut eval = scratch::evaluation(&base.scratch, threaded);
    let mut make_branch = |bettor: usize, parent: usize, defender_own: Vec<f64>| {
        let width = priors[bettor].len();
        let defender_opponent = priors[1 - bettor]
            .iter()
            .zip(&defender_own)
            .map(|(&prior, &reach)| prior * reach)
            .collect::<Vec<_>>();
        // Both histories have the same bettor own reach as the study root.
        // The outside option uses the restricted best response after the
        // opposing prefix, in the same counterfactual units as the new bet.
        let mut outside = vec![0.0; width];
        let mut value = vec![0.0; width];
        base.evaluate_into::<true>(
            parent,
            bettor,
            &defender_opponent,
            &mut outside,
            &mut value,
            &mut eval[base.nodes[parent].depth..],
            threaded.then_some(target.parallel_scratch.as_mut_slice()),
        );
        Branch {
            root: roots[bettor],
            defender_own,
            defender_opponent,
            outside,
            regrets: vec![0.0; width * 2],
            entry: vec![0.0; width],
            value: vec![0.0; priors[0].len().max(priors[1].len())],
        }
    };
    let branches = [
        make_branch(0, 0, vec![1.0; priors[1].len()]),
        make_branch(1, base_checked, check_reach),
    ];
    Some(SelectiveWarm { branches, priors })
}

impl Branch {
    fn entry_reach(&mut self, prior: Option<&[f64]>) {
        for (hand, (entry, row)) in self
            .entry
            .iter_mut()
            .zip(self.regrets.chunks_exact(2))
            .enumerate()
        {
            let outside = row[0].max(0.0);
            let enter = row[1].max(0.0);
            let total = outside + enter;
            let probability = if total > 0.0 { enter / total } else { 0.5 };
            *entry = (ENTRY_FLOOR + (1.0 - ENTRY_FLOOR) * probability)
                * prior.map_or(1.0, |weights| weights[hand]);
        }
    }

    fn update_gadget(&mut self) {
        for (((row, &outside), &inside), &enter) in self
            .regrets
            .chunks_exact_mut(2)
            .zip(&self.outside)
            .zip(&self.value)
            .zip(&self.entry)
        {
            let mixed = (1.0 - enter) * outside + enter * inside;
            let outside = (1.0 - ENTRY_FLOOR) * outside + ENTRY_FLOOR * inside;
            row[0] += outside - mixed;
            row[1] += inside - mixed;
        }
    }
}

impl RiverSolve {
    pub(super) fn selective_warm_step(
        &mut self,
        scratch: &mut [scratch::Frame],
        factors: Discount,
    ) -> bool {
        let Some(mut warm) = self.selective_warm.take() else {
            return false;
        };
        for p in 0..2 {
            for (bettor, branch) in warm.branches.iter_mut().enumerate() {
                let entering = p == bettor;
                branch.entry_reach((!entering).then_some(warm.priors[bettor].as_slice()));
                let (own, opponent) = if entering {
                    (&branch.entry, &branch.defender_opponent)
                } else {
                    (&branch.defender_own, &branch.entry)
                };
                let depth = self.nodes[branch.root].depth;
                self.train(
                    branch.root,
                    p,
                    own,
                    opponent,
                    &mut branch.value[..warm.priors[p].len()],
                    &mut scratch[depth..],
                    (p == 1).then_some(factors),
                    (p == 0 && self.schedule.is_batched()).then_some(factors.average),
                );
                if p == 1 {
                    super::discount(&mut branch.regrets, &mut [], factors);
                }
                if entering {
                    branch.update_gadget();
                }
            }
        }
        self.selective_warm = Some(warm);
        true
    }
}
