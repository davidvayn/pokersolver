//! Frozen f64 evaluation of a river with check, two wagers and no raises.
use super::{scratch::EvalFrame, RiverSolve};

impl RiverSolve {
    pub(super) fn evaluate_river_block(
        &self,
        id: usize,
        p: usize,
        opponent: &[f64],
        response: &mut [f64],
        value: &mut [f64],
        scratch: &mut [EvalFrame],
    ) -> bool {
        let root = &self.nodes[id];
        if !root.river_block || root.children.len() != 3 {
            return false;
        }
        let checked_id = root.children[0];
        let checked = &self.nodes[checked_id];
        if checked.children.len() != 3 || !self.kernel(root.context).supports_paired_values(p) {
            return false;
        }
        let [opening, reaches, first, second, ..] = scratch else {
            return false;
        };
        // The general traversal owns successor EV capture.
        if [&*opening, &*reaches, &*first, &*second]
            .iter()
            .any(|frame| !frame.action_values.is_empty())
        {
            return false;
        }
        if opponent.iter().all(|&w| w == 0.0) {
            value.fill(0.0);
            response.fill(0.0);
            return true;
        }

        let root_is_ours = root.state.to_act == Some(p as u8);
        let (our_id, their_id) = if root_is_ours {
            (id, checked_id)
        } else {
            (checked_id, id)
        };
        let their_node = &self.nodes[their_id];
        let our_wagers = [
            self.nodes[our_id].children[1],
            self.nodes[our_id].children[2],
        ];
        let their_wagers = [their_node.children[1], their_node.children[2]];
        let other_width = opponent.len();
        let policy = &mut reaches.policy[..3 * other_width];
        self.averages().policy(their_id, their_node, policy);
        let check_reach = &mut reaches.other[..other_width];
        let first_reach = &mut reaches.child[..other_width];
        let second_reach = &mut reaches.response[..other_width];
        for (((&w, probabilities), c), (a, b)) in opponent
            .iter()
            .zip(policy.as_chunks::<3>().0)
            .zip(check_reach.iter_mut())
            .zip(first_reach.iter_mut().zip(second_reach.iter_mut()))
        {
            *c = w * probabilities[0];
            *a = w * probabilities[1];
            *b = w * probabilities[2];
        }

        let width = value.len();
        let check_value = &mut opening.child[..width];
        let check_response = &mut opening.response[..width];
        let check = &self.nodes[checked.children[0]];
        self.kernel(root.context).values_into(
            p,
            check_reach,
            check.payoffs[p],
            true,
            check_value,
            &mut opening.masses[..width],
        );
        check_response.copy_from_slice(check_value);
        let our_policy = &mut opening.policy[..3 * width];
        self.averages()
            .policy(our_id, &self.nodes[our_id], our_policy);

        if root_is_ours {
            // This check passes through an opponent decision. Sum its
            // children from zero, starting with the check-down value.
            add_initial_zero(check_value, check_response);
            self.add_river_responses(
                p,
                their_wagers,
                [&*first_reach, &*second_reach],
                check_value,
                check_response,
                [&mut *first, &mut *second],
                &mut reaches.policy,
            );
        }
        self.price_river_wagers(
            p,
            our_wagers,
            if root_is_ours { opponent } else { check_reach },
            width,
            [&mut *first, &mut *second],
            &mut reaches.policy,
        );
        for i in 0..width {
            let [a, b, c] = our_policy.as_chunks::<3>().0[i];
            let [first, second] = [first.child[i], second.child[i]];
            value[i] = ((0.0 + check_value[i] * a) + first * b) + second * c;
            response[i] = f64::NEG_INFINITY
                .max(check_response[i])
                .max(first)
                .max(second);
        }
        if !root_is_ours {
            // The opponent opened. Its check child is our opening decision;
            // their two wagers follow it in the same summation order.
            add_initial_zero(value, response);
            self.add_river_responses(
                p,
                their_wagers,
                [&*first_reach, &*second_reach],
                value,
                response,
                [first, second],
                &mut reaches.policy,
            );
        }
        true
    }

    fn add_river_responses(
        &self,
        p: usize,
        ids: [usize; 2],
        reach: [&[f64]; 2],
        value: &mut [f64],
        response: &mut [f64],
        [first, second]: [&mut EvalFrame; 2],
        policy_scratch: &mut [f64],
    ) {
        let width = value.len();
        let kernel = self.kernel(self.nodes[ids[0]].context);
        let showdowns = ids.map(|id| self.nodes[self.nodes[id].children[1]].payoffs[p]);
        first.masses[..width].fill(0.0);
        second.masses[..width].fill(0.0);
        kernel.values_pair_into(
            p,
            reach,
            showdowns,
            true,
            [&mut first.child[..width], &mut second.child[..width]],
            [&mut first.masses[..width], &mut second.masses[..width]],
        );
        for (((id, reach), showdown), frame) in ids
            .into_iter()
            .zip(reach)
            .zip(showdowns)
            .zip([first, second])
        {
            let node = &self.nodes[id];
            let fold_pay = self.nodes[node.children[0]].payoffs[p][0];
            let folded = &mut frame.response[..width];
            let masses = &mut frame.masses[..width];
            // Reproduce fold_call_into, including the zero-payoff and
            // zero-compatible-mass paths.
            if showdown == [0.0; 3] {
                kernel.values_into(p, reach, [fold_pay; 3], false, folded, masses);
            } else if fold_pay == 0.0 || masses.iter().all(|&mass| mass == 0.0) {
                folded.fill(0.0);
            } else {
                for (fold, &mass) in folded.iter_mut().zip(masses.iter()) {
                    *fold = mass * fold_pay;
                }
            }
            let policy = &mut policy_scratch[..2 * width];
            self.averages().policy(id, node, policy);
            for i in 0..width {
                let [a, b] = policy.as_chunks::<2>().0[i];
                let [fold, call] = [folded[i], frame.child[i]];
                value[i] += (0.0 + fold * a) + call * b;
                response[i] += fold.max(call);
            }
        }
    }

    fn price_river_wagers(
        &self,
        p: usize,
        ids: [usize; 2],
        reach: &[f64],
        width: usize,
        [first, second]: [&mut EvalFrame; 2],
        policy_scratch: &mut [f64],
    ) {
        let other_width = reach.len();
        for (id, frame) in ids.into_iter().zip([&mut *first, &mut *second]) {
            let node = &self.nodes[id];
            let policy = &mut policy_scratch[..2 * other_width];
            self.averages().policy(id, node, policy);
            for ((&w, row), (fold, call)) in reach.iter().zip(policy.as_chunks::<2>().0).zip(
                frame.masses[..other_width]
                    .iter_mut()
                    .zip(&mut frame.other[..other_width]),
            ) {
                *fold = w * row[0];
                *call = w * row[1];
            }
        }
        let kernel = self.kernel(self.nodes[ids[0]].context);
        let payoffs =
            |action: usize| ids.map(|id| self.nodes[self.nodes[id].children[action]].payoffs[p]);
        kernel.values_pair_into(
            p,
            [&first.other[..other_width], &second.other[..other_width]],
            payoffs(1),
            true,
            [&mut first.child[..width], &mut second.child[..width]],
            [&mut first.response[..width], &mut second.response[..width]],
        );
        kernel.values_pair_into(
            p,
            [&first.masses[..other_width], &second.masses[..other_width]],
            payoffs(0),
            false,
            [&mut first.response[..width], &mut second.response[..width]],
            [&mut first.policy[..width], &mut second.policy[..width]],
        );
        for frame in [first, second] {
            for (call, &fold) in frame.child[..width]
                .iter_mut()
                .zip(&frame.response[..width])
            {
                *call = (0.0 + fold) + *call;
            }
        }
    }
}

fn add_initial_zero(value: &mut [f64], response: &mut [f64]) {
    for v in value.iter_mut().chain(response) {
        *v = 0.0 + *v;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::river::{scratch, SolveOptions, TrainingSchedule};
    use crate::{cards::all_combos, game::ComboWeight, rules::Size, GameSpec};

    fn frozen_turn(widths: [usize; 2]) -> RiverSolve {
        let data: serde_json::Value =
            serde_json::from_str(include_str!("../../../data/postflop/reference-v1.json")).unwrap();
        let mut spec: GameSpec =
            serde_json::from_value(data["fixtures"][0]["game"].clone()).unwrap();
        spec.board.truncate(4);
        spec.pot_before_street += 1;
        spec.betting.max_raises = Some(0);
        spec.betting.include_all_in = false;
        spec.betting.streets[1].bets = [vec![], vec![]];
        spec.betting.streets[2].bets =
            std::array::from_fn(|_| vec![Size::To { chips: 4_000 }, Size::To { chips: 25_000 }]);
        spec.ranges = std::array::from_fn(|p| {
            all_combos()
                .into_iter()
                .filter(|h| h.cards().iter().all(|card| !spec.board.contains(card)))
                .skip(p * 31)
                .take(widths[p])
                .map(|h| ComboWeight {
                    combo_key: h.key() as u16,
                    weight: 1.0 + (h.key() % 23) as f64,
                })
                .collect()
        });
        let mut solve = RiverSolve::with_schedule(
            spec,
            SolveOptions::default(),
            // Keep the reference evaluator recursive even when the worker
            // selects the paired implementation for cycle and selective.
            TrainingSchedule::WideFlopAdaptive,
        )
        .unwrap();
        assert_eq!(solve.game.spec.ranges.each_ref().map(Vec::len), widths);
        let packed = solve.packed.as_mut().unwrap();
        for (id, node) in solve.nodes.iter().enumerate() {
            let Some(actor) = node.state.to_act.map(usize::from) else {
                continue;
            };
            let actions = node.children.len();
            let end = node.offset + actions * widths[actor];
            packed.scales[id][1] = 1.0;
            for (i, row) in packed.average[node.offset..end]
                .chunks_exact_mut(actions)
                .enumerate()
            {
                for (a, code) in row.iter_mut().enumerate() {
                    *code = if actions == 2 && id % 3 == a {
                        0
                    } else {
                        ((i * 5 + id * 11 + a * 29) % 101) as u16
                    };
                }
            }
        }
        solve
    }

    #[test]
    fn fused_river_matches_recursive_profile_and_response_bitwise() {
        for widths in [[321, 354], [621, 948]] {
            let solve = frozen_turn(widths);
            let roots: Vec<_> = solve
                .nodes
                .iter()
                .enumerate()
                .filter(|(_, n)| n.river_block)
                .collect();
            assert!(roots.len() > 1);
            for (id, root) in [roots[0], roots[roots.len() - 1]] {
                for p in 0..2 {
                    let valid = &solve.kernel(root.context).valid[1 - p];
                    let first_live = valid.iter().position(|&legal| legal).unwrap();
                    let mut frames = scratch::evaluation(&solve.scratch[root.depth..], false);
                    for mode in 0..4 {
                        let reaches: Vec<_> = valid
                            .iter()
                            .enumerate()
                            .map(|(i, &legal)| match mode {
                                0 if legal => solve.game.spec.ranges[1 - p][i].weight,
                                1 if i == first_live => 0.125,
                                2 if legal && i % 11 == 0 => 1e-200,
                                2 if !legal => 1e-25,
                                _ => 0.0,
                            })
                            .collect();
                        let mut got_value = vec![f64::NAN; widths[p]];
                        let mut got_response = got_value.clone();
                        let mut expected_value = got_value.clone();
                        let mut expected_response = got_response.clone();
                        assert!(solve.evaluate_river_block(
                            id,
                            p,
                            &reaches,
                            &mut got_response,
                            &mut got_value,
                            &mut frames
                        ));
                        solve.evaluate_into::<true>(
                            id,
                            p,
                            &reaches,
                            &mut expected_response,
                            &mut expected_value,
                            &mut frames,
                            None,
                        );
                        for (i, (((v, b), expected_v), expected_b)) in got_value
                            .into_iter()
                            .zip(got_response)
                            .zip(expected_value)
                            .zip(expected_response)
                            .enumerate()
                        {
                            assert_eq!(
                                v.to_bits(),
                                expected_v.to_bits(),
                                "{widths:?} {id} {p} {mode} {i} profile"
                            );
                            assert_eq!(
                                b.to_bits(),
                                expected_b.to_bits(),
                                "{widths:?} {id} {p} {mode} {i} response"
                            );
                        }
                    }
                    frames[1]
                        .action_values
                        .push(scratch::ProfileActionValues::new(
                            root.children[0],
                            3,
                            widths[p],
                        ));
                    assert!(!solve.evaluate_river_block(
                        id,
                        p,
                        &solve.priors(1 - p),
                        &mut vec![0.0; widths[p]],
                        &mut vec![0.0; widths[p]],
                        &mut frames
                    ));
                }
            }
        }
    }
}
