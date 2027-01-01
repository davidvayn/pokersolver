//! Packed river walk with one ordinary opening and an all-in raise.
use super::{
    action_reaches, average_weight, kernel, scratch, update_decision, RiverBatch, Staging, Tables,
    Walk,
};
use crate::{river::tree::Node, rules::Phase};

struct Opening {
    bet: usize,
    shove: usize,
    raised: usize,
}

impl Opening {
    fn read(nodes: &[Node], id: usize) -> Option<Self> {
        let opening = &nodes[id];
        let &[_, bet, shove] = opening.children.as_slice() else {
            return None;
        };
        let [check_action, bet_action, shove_action] = opening.actions.as_slice() else {
            return None;
        };
        if check_action.kind != "check" || bet_action.kind != "bet" || shove_action.kind != "bet" {
            return None;
        }
        let &[fold, call, raised] = nodes[bet].children.as_slice() else {
            return None;
        };
        if nodes[fold].state.phase != Phase::Fold || nodes[call].state.phase != Phase::Showdown {
            return None;
        }
        for id in [shove, raised] {
            let &[fold, call] = nodes[id].children.as_slice() else {
                return None;
            };
            if nodes[fold].state.phase != Phase::Fold || nodes[call].state.phase != Phase::Showdown
            {
                return None;
            }
        }
        Some(Self { bet, shove, raised })
    }
}

impl Walk<'_> {
    pub(in super::super) fn river_direct_raised(
        &self,
        id: usize,
        own: &[f64],
        opponent: &[f64],
        value: &mut [f64],
        tables: &mut Tables,
        stage: &mut Staging,
        scratch: &mut [scratch::Frame],
    ) -> bool {
        let root = &self.nodes[id];
        let Some(&checked_id) = root.children.first() else {
            return false;
        };
        let checked = &self.nodes[checked_id];
        let Some(&check_id) = checked.children.first() else {
            return false;
        };
        let kernel = self.kernel(root);
        if self.nodes[check_id].state.phase != Phase::Showdown
            || !kernel.supports_batched_river(self.p, kernel::MAX_FULL_BATCH_HANDS)
        {
            return false;
        }
        let (Some(root_opening), Some(checked_opening)) = (
            Opening::read(self.nodes, id),
            Opening::read(self.nodes, checked_id),
        ) else {
            return false;
        };

        let p = self.p;
        let root_is_ours = root.state.to_act == Some(p as u8);
        let (our_id, their_id, ours, theirs) = if root_is_ours {
            (id, checked_id, root_opening, checked_opening)
        } else {
            (checked_id, id, checked_opening, root_opening)
        };
        let [frame, reaches, ordinary, shove, raised, ..] = scratch else {
            unreachable!("raised river scratch depth")
        };
        let width = own.len();
        let opposing_width = opponent.len();
        let terminal =
            |id: usize, action: usize| self.nodes[self.nodes[id].children[action]].payoffs[p];
        let codes = |id: usize, actions: usize| {
            let offset = self.nodes[id].offset - tables.base;
            &tables.regrets[offset..offset + actions * opposing_width]
        };
        let check_reach = &mut reaches.own[..opposing_width];
        let bet_reach = &mut reaches.other[..opposing_width];
        let shove_reach = &mut reaches.masses[..opposing_width];
        action_reaches::<3, false>(
            codes(their_id, 3),
            opponent,
            [check_reach, bet_reach, shove_reach],
        );
        let parent_reach = if root_is_ours {
            opponent
        } else {
            &*check_reach
        };
        let wager_fold_reach = &mut ordinary.own[..opposing_width];
        let wager_call_reach = &mut ordinary.other[..opposing_width];
        let wager_raise_reach = &mut ordinary.policy[..opposing_width];
        action_reaches::<3, false>(
            codes(ours.bet, 3),
            parent_reach,
            [wager_fold_reach, wager_call_reach, wager_raise_reach],
        );
        let shove_fold_reach = &mut shove.own[..opposing_width];
        let shove_call_reach = &mut shove.other[..opposing_width];
        action_reaches::<2, false>(
            codes(ours.shove, 2),
            parent_reach,
            [shove_fold_reach, shove_call_reach, &mut []],
        );
        let raise_fold_reach = &mut raised.own[..opposing_width];
        let raise_call_reach = &mut raised.other[..opposing_width];
        action_reaches::<2, false>(
            codes(theirs.raised, 2),
            bet_reach,
            [raise_fold_reach, raise_call_reach, &mut []],
        );

        let (check_value, wagers) = frame.children[..3 * width].split_at_mut(width);
        let (wager_value, shove_value) = wagers.split_at_mut(width);
        let bet_call_value = &mut ordinary.children[..width];
        let shove_call_value = &mut shove.children[..width];
        let bet_mass = &mut ordinary.masses[..width];
        let shove_mass = &mut shove.masses[..width];
        let wager_fold = terminal(ours.bet, 0);
        // Legacy indexed batches infer fold reach as parent minus call.
        // Only the shove response is binary. Use the explicit fold reach
        // separately when the full-width streamed index is unavailable.
        let separate_fold = width.max(opposing_width) <= kernel::MAX_BATCH_HANDS;
        let wager_fold_value = &mut frame.policy[..width];
        if separate_fold {
            kernel.values_into(
                p,
                wager_fold_reach,
                wager_fold,
                false,
                wager_fold_value,
                &mut raised.policy[..width],
            );
            wager_fold_reach.fill(0.0);
        }
        kernel.batched_river_streamed_into(RiverBatch {
            player: p,
            reaches: [bet_reach, shove_reach, wager_call_reach, shove_call_reach],
            fold_reaches: [wager_fold_reach, shove_fold_reach],
            showdown: [
                terminal(theirs.bet, 1),
                terminal(theirs.shove, 1),
                terminal(ours.bet, 1),
                terminal(ours.shove, 1),
            ],
            fold_pay: [
                if separate_fold { 0.0 } else { wager_fold[0] },
                terminal(ours.shove, 0)[0],
            ],
            check_reach,
            check_showdown: self.nodes[check_id].payoffs[p],
            check_value,
            check_mass: &mut frame.masses[..width],
            root_is_ours,
            values: [bet_call_value, shove_call_value, wager_value, shove_value],
            response_mass: [bet_mass, shove_mass],
        });
        if separate_fold {
            for (value, &fold) in wager_value.iter_mut().zip(wager_fold_value.iter()) {
                *value += fold;
            }
        }
        let raise_value = &mut raised.children[..width];
        let raise_mass = &mut raised.masses[..width];
        kernel.response_into(
            p,
            raise_fold_reach,
            raise_call_reach,
            terminal(theirs.raised, 0),
            terminal(theirs.raised, 1),
            raise_value,
            &mut raised.policy[..width],
            raise_mass,
        );
        let facing_raise_call_value = &mut frame.masses[..width];
        kernel.check_mass_into(
            p,
            wager_raise_reach,
            terminal(ours.raised, 1),
            facing_raise_call_value,
            raise_mass,
        );

        // This bettor's jam response and the two responses to the opposite
        // opener have distinct own reaches even though the board is shared.
        let weight = average_weight(self.selective_iteration, id);
        let check_own = &mut frame.own[..width];
        let bet_own = &mut frame.other[..width];
        if weight != 0.0 {
            let offset = self.nodes[our_id].offset - tables.base;
            action_reaches::<3, false>(
                &tables.regrets[offset..offset + 3 * width],
                own,
                [check_own, bet_own, &mut frame.policy[..width]],
            );
        }
        let stored = [our_id, ours.raised, theirs.bet, theirs.shove]
            .into_iter()
            .map(|id| tables.scales[id - tables.first][1])
            .fold(0.0, f64::max);
        let reference = if weight != 0.0 && stored < 1e-24 {
            own.iter()
                .copied()
                .fold(stored, f64::max)
                .max(f64::MIN_POSITIVE)
        } else {
            1.0
        };

        let raise_fold = terminal(ours.raised, 0)[0];
        let bet_fold = terminal(theirs.bet, 0)[0];
        let shove_fold = terminal(theirs.shove, 0)[0];
        update_decision::<2, true>(
            ours.raised,
            &self.nodes[ours.raised],
            if weight != 0.0 { bet_own } else { own },
            [raise_mass, facing_raise_call_value, raise_mass],
            raise_fold,
            wager_value,
            self.discount,
            false,
            weight,
            reference,
            tables,
            stage,
        );

        let respond = |own: &[f64], value: &mut [f64], tables: &mut Tables, stage: &mut Staging| {
            update_decision::<3, true>(
                theirs.bet,
                &self.nodes[theirs.bet],
                own,
                [bet_mass, bet_call_value, raise_value],
                bet_fold,
                value,
                self.discount,
                false,
                weight,
                reference,
                tables,
                stage,
            );
            update_decision::<2, true>(
                theirs.shove,
                &self.nodes[theirs.shove],
                own,
                [shove_mass, shove_call_value, shove_mass],
                shove_fold,
                value,
                self.discount,
                false,
                weight,
                reference,
                tables,
                stage,
            );
        };
        if root_is_ours {
            respond(
                if weight != 0.0 { check_own } else { own },
                check_value,
                tables,
                stage,
            );
        }
        let opener = &self.nodes[our_id];
        update_decision::<3, false>(
            our_id,
            opener,
            own,
            [check_value, wager_value, shove_value],
            1.0,
            value,
            self.discount.at(opener),
            self.adaptive,
            weight,
            reference,
            tables,
            stage,
        );
        if !root_is_ours {
            respond(own, value, tables, stage);
        }
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        cards::all_combos,
        game::{ComboWeight, GameSpec},
        river::{
            kernel::{Hands, Support},
            tree, Discount, TrainingSchedule,
        },
        rules::Size,
    };
    use std::sync::Arc;

    #[test]
    fn raised_river_matches_staged_values_for_both_players() {
        for widths in [[79, 73], [271, 263]] {
            compare_raised_river(widths);
        }
    }

    fn compare_raised_river(widths: [usize; 2]) {
        let fixtures: serde_json::Value = serde_json::from_str(include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../data/postflop/reference-v1.json"
        )))
        .unwrap();
        let mut spec: GameSpec =
            serde_json::from_value(fixtures["fixtures"][0]["game"].clone()).unwrap();
        spec.betting.max_raises = Some(1);
        spec.betting.streets[2].bets =
            std::array::from_fn(|_| vec![Size::Pot { basis_points: 7500 }]);
        spec.betting.streets[2].raises = [vec![], vec![]];
        let combos = all_combos();
        spec.ranges = std::array::from_fn(|seat| {
            (0..combos.len())
                .map(|i| combos[(503 * i + 271 * seat) % combos.len()])
                .filter(|combo| combo.cards().iter().all(|card| !spec.board.contains(card)))
                .take(widths[seat])
                .enumerate()
                .map(|(i, combo)| ComboWeight {
                    combo_key: combo.key() as u16,
                    weight: 1.0 + i as f64 / 32.0,
                })
                .collect()
        });
        let game = spec.validate().unwrap();
        let (nodes, _, cells) =
            tree::build(&game, 32, TrainingSchedule::WideFlopSelective).unwrap();
        assert!(!nodes[0].river_block);
        let mut support = Support::new(&game);
        support.batched = true;
        support.full_index = true;
        support.extra_index_bytes_per_hand = 32;
        let hands = [Hands::new(Arc::new(support), &game.spec.board)];
        let frames = &mut scratch::frames(&nodes, widths.into_iter().max().unwrap(), false);
        let stage = &mut Staging {
            regrets: vec![0.0; cells],
            average: vec![0.0; cells],
        };
        let priors = game
            .spec
            .ranges
            .each_ref()
            .map(|range| range.iter().map(|h| h.weight).collect::<Vec<_>>());
        for p in 0..2 {
            let own = &priors[p];
            let opponent = &priors[1 - p];
            let mut regrets: Vec<_> = (0..cells).map(|i| (500 + i % 137) as i16).collect();
            let mut average: Vec<_> = (0..cells).map(|i| (10 + i % 31) as u16).collect();
            let mut scales = vec![[1.0, 0.1]; nodes.len()];
            let mut old_regrets = regrets.clone();
            let mut old_average = average.clone();
            let mut old_scales = scales.clone();
            let mut staged = Tables {
                regrets: &mut old_regrets,
                average: &mut old_average,
                scales: &mut old_scales,
                base: 0,
                first: 0,
                #[cfg(feature = "parallel")]
                sample: None,
                #[cfg(feature = "parallel")]
                gain: 0.0,
            };
            let mut fast = Tables {
                regrets: &mut regrets,
                average: &mut average,
                scales: &mut scales,
                base: 0,
                first: 0,
                #[cfg(feature = "parallel")]
                sample: None,
                #[cfg(feature = "parallel")]
                gain: 0.0,
            };
            let walk = Walk {
                selective_iteration: None,
                accelerated: true,
                adaptive: false,
                turn_cycle: true,
                game: &game,
                nodes: &nodes,
                hands: &hands,
                context_kernel: &[0],
                runouts: None,
                p,
                discount: Discount {
                    positive: 0.7,
                    negative: 0.8,
                    average: 0.9,
                },
                #[cfg(feature = "parallel")]
                finished: &[],
            };
            let mut expected = vec![0.0; own.len()];
            let mut output = vec![0.0; own.len()];
            walk.river(
                0,
                nodes.len(),
                own,
                opponent,
                &mut expected,
                &mut staged,
                stage,
                frames,
            );
            assert!(
                walk.river_direct(0, own, opponent, &mut output, &mut fast, stage, frames),
                "seat {p}, widths {widths:?}"
            );
            for (got, want) in output.into_iter().zip(expected) {
                assert!((got - want).abs() <= 2e-5, "seat {p}: {got} vs {want}");
            }
            for (id, n) in nodes.iter().enumerate() {
                let Some(actor) = n.state.to_act.map(usize::from) else {
                    continue;
                };
                let cells = n.offset..n.offset + n.actions.len() * game.spec.ranges[actor].len();
                if actor == p {
                    assert!(fast.scales[id][1] > 0.0);
                    for (&a, &b) in fast.average[cells.clone()]
                        .iter()
                        .zip(&staged.average[cells])
                    {
                        assert!(
                            (i32::from(a) - i32::from(b)).abs() <= 2,
                            "seat {p}, node {id}: {a} vs {b}"
                        );
                    }
                } else {
                    assert_eq!(fast.regrets[cells.clone()], staged.regrets[cells.clone()]);
                    assert_eq!(fast.average[cells.clone()], staged.average[cells]);
                    assert_eq!(fast.scales[id], staged.scales[id]);
                }
            }
        }
    }
}
