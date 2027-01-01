//! Check and shove are the only opening options at both decisions.
use super::{action_reaches, kernel, scratch, update_decision, RiverBatch, Staging, Tables, Walk};

static ZERO_REACH: [f64; kernel::MAX_FULL_BATCH_HANDS] = [0.0; kernel::MAX_FULL_BATCH_HANDS];

impl Walk<'_> {
    pub(super) fn river_direct_jam(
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
        let checked_id = root.children[0];
        let checked = &self.nodes[checked_id];
        let kernel = self.kernel(root);
        if root.children.len() != 2
            || checked.children.len() != 2
            || !root.actions[1].all_in
            || !checked.actions[1].all_in
            || !kernel.supports_batched_river(self.p, kernel::MAX_FULL_BATCH_HANDS)
        {
            return false;
        }

        let p = self.p;
        let root_is_ours = root.state.to_act == Some(p as u8);
        let (our_id, other) = if root_is_ours {
            (id, checked)
        } else {
            (checked_id, root)
        };
        let ours = &self.nodes[our_id];
        let response_id = other.children[1];
        let response = &self.nodes[response_id];
        let wager = &self.nodes[ours.children[1]];
        let check = &self.nodes[checked.children[0]];
        let terminal =
            |node: &super::Node, action: usize| self.nodes[node.children[action]].payoffs[p];
        let [frame, reaches, pair, inactive, ..] = scratch else {
            unreachable!("river block scratch depth")
        };
        let width = own.len();
        let opposing_width = opponent.len();
        let check_reach = &mut reaches.own[..opposing_width];
        let bet_reach = &mut reaches.other[..opposing_width];
        let hands = |offset: usize| {
            let start = offset - tables.base;
            &tables.regrets[start..start + 2 * opposing_width]
        };
        action_reaches::<2, false>(
            hands(other.offset),
            opponent,
            [&mut *check_reach, &mut *bet_reach, &mut []],
        );
        let parent_reach = if root_is_ours {
            opponent
        } else {
            &*check_reach
        };
        let fold = &mut pair.own[..opposing_width];
        let call = &mut pair.other[..opposing_width];
        action_reaches::<2, false>(hands(wager.offset), parent_reach, [fold, call, &mut []]);

        // Only lanes zero and two carry showdown reach. The other lanes
        // share initialized zeros and use existing scratch for their outputs.
        let zero = &ZERO_REACH[..opposing_width];
        let (check_value, wager_value) = frame.children[..2 * width].split_at_mut(width);
        let call_value = &mut pair.children[..width];
        let response_mass = &mut pair.masses[..width];
        kernel.batched_river_streamed_into(RiverBatch {
            player: p,
            reaches: [bet_reach, zero, call, zero],
            fold_reaches: [fold, zero],
            showdown: [
                terminal(response, 1),
                [0.0; 3],
                terminal(wager, 1),
                [0.0; 3],
            ],
            fold_pay: [terminal(wager, 0)[0], 0.0],
            check_reach,
            check_showdown: check.payoffs[p],
            check_value: &mut *check_value,
            check_mass: &mut frame.masses[..width],
            root_is_ours,
            values: [
                &mut *call_value,
                &mut inactive.children[..width],
                &mut *wager_value,
                &mut inactive.own[..width],
            ],
            response_mass: [&mut *response_mass, &mut inactive.masses[..width]],
        });

        let stored = tables.scales[our_id - tables.first][1]
            .max(tables.scales[response_id - tables.first][1]);
        let reference = if stored < 1e-24 {
            own.iter()
                .copied()
                .fold(stored, f64::max)
                .max(f64::MIN_POSITIVE)
        } else {
            1.0
        };
        let update_response =
            |reach: &[f64], value: &mut [f64], tables: &mut Tables, stage: &mut Staging| {
                update_decision::<2, true>(
                    response_id,
                    response,
                    reach,
                    [response_mass, call_value, response_mass],
                    terminal(response, 0)[0],
                    value,
                    self.discount,
                    false,
                    1.0,
                    reference,
                    tables,
                    stage,
                );
            };
        if root_is_ours {
            let own_check = &mut frame.own[..width];
            let start = ours.offset - tables.base;
            action_reaches::<2, true>(
                &tables.regrets[start..start + 2 * width],
                own,
                [&mut *own_check, &mut [], &mut []],
            );
            update_response(own_check, check_value, tables, stage);
        }
        // Keep the original two-action update cadence and pass the incoming
        // opening value to the parent. Every decision records its average.
        update_decision::<2, false>(
            our_id,
            ours,
            own,
            [check_value, wager_value, check_value],
            1.0,
            value,
            self.discount.at(ours),
            false,
            1.0,
            reference,
            tables,
            stage,
        );
        if !root_is_ours {
            update_response(own, value, tables, stage);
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
        river::{tree, Discount, TrainingSchedule},
    };
    use std::sync::Arc;

    #[test]
    fn jam_only_values_match_the_staged_walk_and_keep_opponent_rows_frozen() {
        let cases: serde_json::Value = serde_json::from_str(include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../data/postflop/reference-v1.json"
        )))
        .unwrap();
        let mut spec: GameSpec =
            serde_json::from_value(cases["fixtures"][0]["game"].clone()).unwrap();
        spec.board = vec![0, 5, 10, 15, 24];
        spec.stacks = [12_001, 12_001];
        spec.pot_before_street = 9_001;
        spec.betting.include_all_in = true;
        spec.betting.streets[2].bets = [Vec::new(), Vec::new()];
        let combos = all_combos();
        let rows = 271;
        spec.ranges = std::array::from_fn(|seat| {
            (0..combos.len())
                .map(|i| combos[(503 * i + 271 * seat) % combos.len()])
                .filter(|combo| combo.cards().iter().all(|card| !spec.board.contains(card)))
                .take(rows - 8 * seat)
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
        assert!(nodes[0].river_block);
        let mut support = kernel::Support::new(&game);
        support.batched = true;
        support.full_index = true;
        let hands = [kernel::Hands::new(Arc::new(support), &game.spec.board)];
        let scratch = &mut scratch::frames(&nodes, rows, false);
        let stage = &mut Staging {
            regrets: vec![0.0; cells],
            average: vec![0.0; cells],
        };
        for p in 0..2 {
            let own = vec![1.0; game.spec.ranges[p].len()];
            let opponent: Vec<_> = game.spec.ranges[1 - p]
                .iter()
                .map(|hand| hand.weight)
                .collect();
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
            let walk = Walk {
                selective_iteration: Some(2),
                accelerated: true,
                adaptive: true,
                turn_cycle: false,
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
            assert!(!walk.river_direct(
                0,
                &own,
                &opponent,
                &mut expected,
                &mut staged,
                stage,
                scratch
            ));
            walk.river(
                0,
                nodes.len(),
                &own,
                &opponent,
                &mut expected,
                &mut staged,
                stage,
                scratch,
            );

            let mut packed_rows = Tables {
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
                turn_cycle: true,
                ..walk
            };
            let mut result = vec![0.0; own.len()];
            assert!(walk.river_direct(
                0,
                &own,
                &opponent,
                &mut result,
                &mut packed_rows,
                stage,
                scratch
            ));
            for (&got, want) in result.iter().zip(expected) {
                assert!((got - want).abs() <= 2e-5, "seat {p}: {got} vs {want}");
            }
            for (id, n) in nodes.iter().enumerate() {
                let Some(actor) = n.state.to_act.map(usize::from) else {
                    continue;
                };
                let cells = n.offset..n.offset + 2 * game.spec.ranges[actor].len();
                if actor == p {
                    assert!(packed_rows.scales[id][1] > 0.1);
                } else {
                    assert_eq!(
                        packed_rows.regrets[cells.clone()],
                        staged.regrets[cells.clone()]
                    );
                    assert_eq!(packed_rows.average[cells.clone()], staged.average[cells]);
                    assert_eq!(packed_rows.scales[id], staged.scales[id]);
                }
            }
        }
    }
}
