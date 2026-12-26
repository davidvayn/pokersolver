//! Prepare all opposing reaches together. Our regret rows are disjoint from
//! every policy row used to split reach on this alternating walk.
use super::super::{kernel::RiverBatch, tree::Node};
use super::{
    fixed_opponent_reaches, normalize_rows, scratch, update_fixed_action_values, update_fixed_rows,
    Training,
};

impl Training<'_> {
    pub(super) fn river_batch(
        &mut self,
        id: usize,
        p: usize,
        own: &[f64],
        opponent: &[f64],
        value: &mut [f64],
        frame: &mut scratch::Frame,
        tail: &mut [scratch::Frame],
    ) {
        let root = &self.nodes[id];
        let checked = &self.nodes[root.children[0]];
        let root_is_ours = root.state.to_act == Some(p as u8);
        let (ours, other) = if root_is_ours {
            (root, checked)
        } else {
            (checked, root)
        };
        let responses = [other.children[1], other.children[2]].map(|id| &self.nodes[id]);
        let wagers = [ours.children[1], ours.children[2]].map(|id| &self.nodes[id]);
        let check = &self.nodes[checked.children[0]];
        let width = own.len();
        let opposing_width = opponent.len();
        let [reaches, left, right, ..] = tail else {
            unreachable!("river block scratch depth")
        };
        let (check_reach, bet_reach, shove_reach) = (
            &mut reaches.own[..opposing_width],
            &mut reaches.other[..opposing_width],
            &mut reaches.masses[..opposing_width],
        );

        let opponent_discount = self.opponent_discount();
        let other_offset = other.offset - self.base;
        let other_cells = other_offset..other_offset + 3 * opposing_width;
        fixed_opponent_reaches::<3>(
            opponent,
            &mut self.regrets[other_cells.clone()],
            &mut self.average[other_cells],
            [&mut *check_reach, &mut *bet_reach, &mut *shove_reach],
            opponent_discount.map(|d| d.at(other)),
        );

        let mut faced_wagers = [left, right];
        let parent_reach = if root_is_ours {
            opponent
        } else {
            &*check_reach
        };
        for (node, reach) in wagers.into_iter().zip(faced_wagers.iter_mut()) {
            let offset = node.offset - self.base;
            let cells = offset..offset + 2 * opposing_width;
            fixed_opponent_reaches::<2>(
                parent_reach,
                &mut self.regrets[cells.clone()],
                &mut self.average[cells],
                [
                    &mut reach.own[..opposing_width],
                    &mut reach.other[..opposing_width],
                    &mut [],
                ],
                opponent_discount,
            );
        }
        let [left, right] = faced_wagers;
        let terminal = |node: &Node, action: usize| self.nodes[node.children[action]].payoffs[p];
        let [bet_call, shove_call] = responses.map(|node| terminal(node, 1));
        let [wager_call, all_in_call] = wagers.map(|node| terminal(node, 1));
        let [wager_fold, all_in_fold] = wagers.map(|node| terminal(node, 0)[0]);
        let kernel = &self.hands[self.context_kernel[root.context]];
        let active_values = &mut frame.children[..3 * width];
        let (check_value, wager_values) = active_values.split_at_mut(width);
        let (wager_value, all_in_value) = wager_values.split_at_mut(width);
        let check_mass = &mut frame.masses[..width];

        let bet_call_value = &mut left.children[..width];
        let shove_call_value = &mut right.children[..width];
        let bet_mass = &mut left.masses[..width];
        let shove_mass = &mut right.masses[..width];
        kernel.batched_river_into(RiverBatch {
            player: p,
            reaches: [
                bet_reach,
                shove_reach,
                &left.other[..opposing_width],
                &right.other[..opposing_width],
            ],
            fold_reaches: [&left.own[..opposing_width], &right.own[..opposing_width]],
            showdown: [bet_call, shove_call, wager_call, all_in_call],
            fold_pay: [wager_fold, all_in_fold],
            check_reach,
            check_showdown: check.payoffs[p],
            check_value: &mut *check_value,
            check_mass,
            root_is_ours,
            values: [
                &mut *bet_call_value,
                &mut *shove_call_value,
                wager_value,
                all_in_value,
            ],
            response_mass: [&mut *bet_mass, &mut *shove_mass],
        });

        let our_offset = ours.offset - self.base;
        let our_cells = our_offset..our_offset + 3 * width;
        let our_discount = self.own_discount().map(|d| d.at(ours));
        let response_data = [
            (responses[0], &bet_mass[..], &bet_call_value[..]),
            (responses[1], &shove_mass[..], &shove_call_value[..]),
        ];
        if root_is_ours {
            let policy = &mut frame.policy[..3 * width];
            normalize_rows(
                &mut self.regrets[our_cells.clone()],
                &mut self.average[our_cells.clone()],
                policy,
                3,
                None,
            );
            let check_own = &mut frame.own[..width];
            for ((next, &w), row) in check_own.iter_mut().zip(own).zip(policy.as_chunks::<3>().0) {
                *next = w * row[0];
            }
            for (node, mass, call) in response_data {
                self.river_batch_update_response(node, p, check_own, mass, call, check_value);
            }
            update_fixed_rows::<3, 6, true>(
                own,
                policy,
                active_values,
                &mut self.regrets[our_cells.clone()],
                &mut self.average[our_cells],
                value,
                &ours.regret_weights,
                our_discount,
            );
        } else {
            update_fixed_rows::<3, 6, false>(
                own,
                &[],
                active_values,
                &mut self.regrets[our_cells.clone()],
                &mut self.average[our_cells],
                value,
                &ours.regret_weights,
                our_discount,
            );
            for (node, mass, call) in response_data {
                self.river_batch_update_response(node, p, own, mass, call, value);
            }
        }
    }

    fn river_batch_update_response(
        &mut self,
        node: &Node,
        p: usize,
        own: &[f64],
        mass: &[f64],
        call: &[f64],
        value: &mut [f64],
    ) {
        let discount = self.own_discount();
        let offset = node.offset - self.base;
        let cells = offset..offset + 2 * own.len();
        update_fixed_action_values::<2, 4, false, true, true>(
            own,
            &[],
            [mass, call, mass],
            self.nodes[node.children[0]].payoffs[p][0],
            &mut self.regrets[cells.clone()],
            &mut self.average[cells],
            value,
            &node.regret_weights,
            discount,
        );
    }
}
