//! A river opening with at most two wagers and no raises. All betting after
//! the two check decisions is a final fold/call pair.
use super::super::tree::Shape;
use super::{
    fixed_opponent_reaches, normalize_rows, scratch, update_fixed_action_values, update_fixed_rows,
    Training,
};
use crate::rules::{Action, Phase, State};
use std::sync::Arc;

// Inspect the shared betting shape once, before expanding public histories.
pub(in super::super) fn supports_river_block(
    state: &State,
    actions: &[Action],
    children: &[Arc<Shape>],
) -> bool {
    fn check_and_wagers(actions: &[Action], children: &[Arc<Shape>]) -> bool {
        (2..=3).contains(&actions.len())
            && actions[0].kind == "check"
            && actions[1..].iter().all(|a| a.kind == "bet")
            && children[1..].iter().all(|wager| {
                matches!(&wager.children[..], [fold, call]
                    if fold.state.phase == Phase::Fold && call.state.phase == Phase::Showdown)
            })
    }

    if state.board.len() != 5
        || state.phase != Phase::Decision
        || state.acted.iter().any(|&acted| acted)
        || !check_and_wagers(actions, children)
    {
        return false;
    }
    let checked = &children[0];
    checked.state.phase == Phase::Decision
        && check_and_wagers(&checked.actions, &checked.children)
        && checked.children[0].state.phase == Phase::Showdown
}

impl Training<'_> {
    pub(super) fn river_block(
        &mut self,
        id: usize,
        p: usize,
        own: &[f64],
        opponent: &[f64],
        value: &mut [f64],
        frame: &mut scratch::Frame,
        tail: &mut [scratch::Frame],
    ) {
        let node = &self.nodes[id];
        if self.batch_hand_limit != 0
            && node.children.len() == 3
            && self.nodes[node.children[0]].children.len() == 3
            && self
                .kernel(node.context)
                .supports_batched_river(p, self.batch_hand_limit)
        {
            self.river_batch(id, p, own, opponent, value, frame, tail);
        } else {
            self.river_choice::<true>(id, p, own, opponent, value, frame, tail);
        }
    }

    fn river_choice<const OPENING: bool>(
        &mut self,
        id: usize,
        p: usize,
        own: &[f64],
        opponent: &[f64],
        value: &mut [f64],
        frame: &mut scratch::Frame,
        tail: &mut [scratch::Frame],
    ) {
        let n = &self.nodes[id];
        let ours = n.state.to_act == Some(p as u8);
        let width = own.len();
        let actions = n.children.len();
        let len = actions * if ours { width } else { opponent.len() };
        let start = n.offset - self.base;
        let rows = start..start + len;
        let discount = if ours {
            self.own_discount()
        } else {
            self.opponent_discount()
        };
        let factors = discount.map(|d| d.at(n));
        let (next, rest) = tail.split_first_mut().expect("river block depth");
        let siblings = (actions == 3 && self.kernel(n.context).supports_paired_values(p))
            .then(|| [n.children[1], n.children[2]]);
        let check = n.children[0];
        let check_node = &self.nodes[check];
        if ours {
            let values = &mut frame.children[..actions * width];
            let (checked, wagered) = values.split_at_mut(width);
            let policy = if OPENING {
                let policy = &mut frame.policy[..len];
                normalize_rows(
                    &mut self.regrets[rows.clone()],
                    &mut self.average[rows.clone()],
                    policy,
                    actions,
                    None,
                );
                // Opposing fold/call responds only to opponent reach. The
                // check line can return the decision to us, so carry our
                // check probability there for later averaging.
                let reach = &mut frame.own[..width];
                match actions {
                    2 => first_reach::<2>(own, policy, reach),
                    _ => first_reach::<3>(own, policy, reach),
                }
                self.river_after_check(check, p, reach, opponent, checked, next, rest);
                &policy[..]
            } else {
                // Our reach matters only at this node. Read its policy
                // during the update, after computing the action values.
                self.terminal_value(check_node, p, opponent, checked, &mut next.masses[..width]);
                &[]
            };
            if let Some(children) = siblings.filter(|_| opponent.iter().any(|&w| w != 0.0)) {
                let (first, second) = wagered.split_at_mut(width);
                self.paired_opponent_responses(
                    children,
                    p,
                    opponent,
                    [first, second],
                    [next, &mut rest[0]],
                );
            } else {
                for (&child, wagered) in n.children[1..].iter().zip(wagered.chunks_exact_mut(width))
                {
                    self.final_pair_opponent(child, p, opponent, wagered, next);
                }
            }
            let regrets = &mut self.regrets[rows.clone()];
            let average = &mut self.average[rows];
            match actions {
                2 => update_fixed_rows::<2, 4, OPENING>(
                    own,
                    policy,
                    values,
                    regrets,
                    average,
                    value,
                    &n.regret_weights,
                    factors,
                ),
                _ => update_fixed_rows::<3, 6, OPENING>(
                    own,
                    policy,
                    values,
                    regrets,
                    average,
                    value,
                    &n.regret_weights,
                    factors,
                ),
            }
        } else {
            let reaches = [
                &mut frame.own[..opponent.len()],
                &mut frame.other[..opponent.len()],
                &mut frame.masses[..opponent.len()],
            ];
            let regrets = &mut self.regrets[rows.clone()];
            let average = &mut self.average[rows];
            match actions {
                2 => fixed_opponent_reaches::<2>(opponent, regrets, average, reaches, factors),
                _ => fixed_opponent_reaches::<3>(opponent, regrets, average, reaches, factors),
            }
            let reaches =
                [&frame.own, &frame.other, &frame.masses].map(|reach| &reach[..opponent.len()]);
            if OPENING {
                self.river_after_check(check, p, own, reaches[0], value, next, rest);
            } else {
                self.terminal_value(check_node, p, reaches[0], value, &mut next.masses[..width]);
            }
            // Preserve the first addition from the general opponent decision.
            for check in value.iter_mut() {
                *check += 0.0;
            }
            let own_zero = own.iter().all(|&w| w == 0.0);
            if let Some(children) = siblings {
                let opposing_reach = [reaches[1], reaches[2]];
                if (!own_zero
                    || opposing_reach
                        .iter()
                        .all(|reach| reach.iter().any(|&w| w != 0.0)))
                    && self.paired_own_responses(
                        children,
                        p,
                        own,
                        opposing_reach,
                        value,
                        [next, &mut rest[0]],
                    )
                {
                    return;
                }
            }
            for (&child, &opponent) in n.children[1..].iter().zip(&reaches[1..]) {
                if own_zero && opponent.iter().all(|&w| w == 0.0) {
                    self.discount_skipped(child, p);
                    // The running sum already absorbed its initial +0.0.
                } else {
                    self.final_pair_own::<true>(child, p, own, opponent, value, next);
                }
            }
        }
    }

    /// Each wager has its own fold/call policy. Pair the two fold leaves
    /// and the two showdown leaves on their common board.
    fn paired_opponent_responses(
        &mut self,
        children: [usize; 2],
        p: usize,
        opponent: &[f64],
        [first, second]: [&mut [f64]; 2],
        mut frames: [&mut scratch::Frame; 2],
    ) {
        let width = first.len();
        let opposing_width = opponent.len();
        let discount = self.opponent_discount();
        let [fold_pay, call_pay] = self.sibling_payoffs(children, p);
        for (&id, frame) in children.iter().zip(&mut frames) {
            let start = self.nodes[id].offset - self.base;
            let range = start..start + 2 * opposing_width;
            fixed_opponent_reaches::<2>(
                opponent,
                &mut self.regrets[range.clone()],
                &mut self.average[range],
                [
                    &mut frame.own[..opposing_width],
                    &mut frame.other[..opposing_width],
                    &mut [],
                ],
                discount,
            );
        }
        let [left, right] = frames;
        let kernel = self.kernel(self.nodes[children[0]].context);
        kernel.values_pair_into(
            p,
            [
                &left.other[..opposing_width],
                &right.other[..opposing_width],
            ],
            call_pay,
            true,
            [&mut *first, &mut *second],
            [&mut left.masses[..width], &mut right.masses[..width]],
        );
        let left_fold = &mut left.children[..width];
        let right_fold = &mut right.children[..width];
        kernel.values_pair_into(
            p,
            [&left.own[..opposing_width], &right.own[..opposing_width]],
            fold_pay,
            false,
            [&mut *left_fold, &mut *right_fold],
            [&mut left.masses[..width], &mut right.masses[..width]],
        );
        for (call, fold) in [(first, left_fold), (second, right_fold)] {
            for (call, &fold) in call.iter_mut().zip(fold.iter()) {
                *call = (0.0 + fold) + *call;
            }
        }
    }

    /// On our response, the fold derives from the showdown's compatible
    /// mass. Update the two siblings in their original accumulation order.
    fn paired_own_responses(
        &mut self,
        children: [usize; 2],
        p: usize,
        own: &[f64],
        reach: [&[f64]; 2],
        value: &mut [f64],
        [left, right]: [&mut scratch::Frame; 2],
    ) -> bool {
        let discount = self.own_discount();
        let [fold_pay, call_pay] = self.sibling_payoffs(children, p);
        if fold_pay.iter().any(|pay| pay[0] == 0.0) || call_pay.contains(&[0.0; 3]) {
            return false;
        }
        let width = own.len();
        let first_masses = &mut left.masses[..width];
        let second_masses = &mut right.masses[..width];
        first_masses.fill(0.0);
        second_masses.fill(0.0);
        let first_call = &mut left.children[..width];
        let second_call = &mut right.children[..width];
        self.kernel(self.nodes[children[0]].context)
            .values_pair_into(
                p,
                reach,
                call_pay,
                true,
                [&mut *first_call, &mut *second_call],
                [&mut *first_masses, &mut *second_masses],
            );
        for ((id, pay), (call, masses)) in children
            .into_iter()
            .zip(fold_pay)
            .zip([(first_call, first_masses), (second_call, second_masses)])
        {
            let node = &self.nodes[id];
            let scale = if masses.iter().all(|&m| m == 0.0) {
                masses.fill(0.0);
                1.0
            } else {
                pay[0]
            };
            let start = node.offset - self.base;
            let cells = start..start + 2 * width;
            update_fixed_action_values::<2, 4, false, true, true>(
                own,
                &[],
                [masses, call, masses],
                scale,
                &mut self.regrets[cells.clone()],
                &mut self.average[cells],
                value,
                &node.regret_weights,
                discount,
            );
        }
        true
    }

    fn sibling_payoffs(&self, children: [usize; 2], p: usize) -> [[[f64; 3]; 2]; 2] {
        let [[first_fold, first_call], [second_fold, second_call]] = children.map(|id| {
            let children = &self.nodes[id].children;
            [
                self.nodes[children[0]].payoffs[p],
                self.nodes[children[1]].payoffs[p],
            ]
        });
        [[first_fold, second_fold], [first_call, second_call]]
    }

    fn river_after_check(
        &mut self,
        id: usize,
        p: usize,
        own: &[f64],
        opponent: &[f64],
        value: &mut [f64],
        frame: &mut scratch::Frame,
        tail: &mut [scratch::Frame],
    ) {
        if own.iter().all(|&w| w == 0.0) && opponent.iter().all(|&w| w == 0.0) {
            value.fill(0.0);
            self.discount_skipped(id, p);
        } else {
            self.river_choice::<false>(id, p, own, opponent, value, frame, tail);
        }
    }
}

fn first_reach<const ACTIONS: usize>(source: &[f64], policy: &[f64], reach: &mut [f64]) {
    for ((&w, row), next) in source
        .iter()
        .zip(policy.as_chunks::<ACTIONS>().0)
        .zip(reach)
    {
        *next = w * row[0];
    }
}

#[cfg(test)]
mod tests {
    use super::super::super::{scratch, Discount, RiverSolve, SolveOptions, TrainingSchedule};
    use crate::{
        cards::all_combos,
        game::{ComboWeight, GameSpec},
        rules::Size,
    };

    #[test]
    fn river_block_matches_general_training_with_either_schedule() {
        for width in [32, 65] {
            compare_block(width);
        }
    }

    fn compare_block(width: usize) {
        let data: serde_json::Value =
            serde_json::from_str(include_str!("../../../../data/postflop/reference-v1.json"))
                .unwrap();
        let mut spec: GameSpec =
            serde_json::from_value(data["fixtures"][0]["game"].clone()).unwrap();
        spec.betting.max_raises = Some(0);
        spec.betting.streets[2].bets = [vec![Size::To { chips: 1_000 }], vec![]];
        if width >= 65 {
            spec.betting.streets[2].bets[1] = spec.betting.streets[2].bets[0].clone();
        }
        let combos = all_combos();
        spec.ranges = std::array::from_fn(|seat| {
            (0..combos.len())
                .map(|i| combos[(503 * i + 271 * seat) % combos.len()])
                .filter(|combo| combo.cards().iter().all(|c| !spec.board.contains(c)))
                .take(width - seat)
                .enumerate()
                .map(|(i, combo)| ComboWeight {
                    combo_key: combo.key() as u16,
                    weight: 1.0 + i as f64 / 32.0,
                })
                .collect()
        });
        let exact = |a: &[f64], b: &[f64]| {
            assert_eq!(a.len(), b.len());
            for (cell, (&a, &b)) in a.iter().zip(b).enumerate() {
                assert_eq!(a.to_bits(), b.to_bits(), "cell {cell}: {a} vs {b}");
            }
        };
        for schedule in [TrainingSchedule::Classic, TrainingSchedule::WideFlop] {
            let setup = || {
                // The same river geometry is used inside a wide-flop solve.
                let mut solve =
                    RiverSolve::with_schedule(spec.clone(), SolveOptions::default(), schedule)
                        .unwrap();
                assert!(solve.nodes[0].river_block);
                assert!(solve.nodes[1..].iter().all(|n| !n.river_block));
                for (cell, (regret, average)) in
                    solve.regrets.iter_mut().zip(&mut solve.average).enumerate()
                {
                    *regret = (cell % 9) as f64 - 4.0;
                    *average = (cell % 13) as f64 / 16.0;
                }
                solve
            };
            let mut block = setup();
            let mut general = setup();
            general.nodes[0].disable_river_block_for_test();
            let mut block_frames = scratch::frames(&block.nodes, width, false);
            let mut general_frames = scratch::frames(&general.nodes, width, false);
            for case in 0..6 {
                for seat in 0..2 {
                    let mut own = vec![1.0; width - seat];
                    let mut opponent = block.priors(1 - seat);
                    match case {
                        1 => own.fill(0.0),
                        2 => opponent.fill(-0.0),
                        3 => {
                            own.fill(0.0);
                            opponent.fill(0.0);
                        }
                        4 => {
                            for w in own.iter_mut().step_by(2) {
                                *w = 0.0;
                            }
                            for w in opponent.iter_mut().skip(1).step_by(3) {
                                *w = 0.0;
                            }
                        }
                        _ => {}
                    }
                    let discount = (seat == 1).then_some(Discount {
                        positive: 0.625,
                        negative: if schedule == TrainingSchedule::Classic {
                            0.5
                        } else {
                            0.9
                        },
                        average: 0.375,
                    });
                    let mut expected = vec![0.0; own.len()];
                    let mut actual = vec![0.0; own.len()];
                    general.train(
                        0,
                        seat,
                        &own,
                        &opponent,
                        &mut expected,
                        &mut general_frames,
                        discount,
                        None,
                    );
                    block.train(
                        0,
                        seat,
                        &own,
                        &opponent,
                        &mut actual,
                        &mut block_frames,
                        discount,
                        None,
                    );
                    exact(&actual, &expected);
                    exact(&block.regrets, &general.regrets);
                    exact(&block.average, &general.average);
                }
            }
        }
    }
}
