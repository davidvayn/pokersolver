//! Exact conditional all-in runout payoff matrices used during training only.
use super::{kernel::Hands, tree::Node};
use crate::{game::ValidatedGame, payoff, rules::Phase};
use std::collections::HashMap;

const MAX_WIDTH: usize = 32;
const MAX_KERNELS: usize = 50;
const NO_KERNEL: u8 = u8::MAX;
const FLOP_SLOT: usize = 52;
const SLOT_COUNT: usize = FLOP_SLOT + 1;
const TURN_RUNOUTS: u16 = 44;
const FLOP_RUNOUTS: u16 = 45 * TURN_RUNOUTS;

type Outcomes = [u16; 3]; // Counts of seat 0 loss, tie, and win.
type ChipPayoffs = [[i64; 3]; 2]; // Same outcome order for both players.

#[derive(Clone, Copy, Hash, Eq, PartialEq)]
struct MatrixKey {
    context: usize,
    chips: ChipPayoffs,
}

pub(super) struct Runouts {
    nodes: Vec<u8>,
    matrices: Vec<[Vec<f64>; 2]>,
}

pub(super) fn peak(widths: [usize; 2], tree_nodes: u64) -> Option<u64> {
    if widths.iter().any(|&width| width > MAX_WIDTH) {
        return Some(0);
    }
    let bytes_per_pair = SLOT_COUNT * size_of::<Outcomes>() + MAX_KERNELS * 2 * size_of::<f64>();
    // The node index stores one byte per node. Payoff keys, map gaps, and
    // container allocations also fit in the fixed allowance.
    tree_nodes.checked_add((widths[0] * widths[1] * bytes_per_pair + 32 * 1024) as u64)
}

impl Runouts {
    pub(super) fn compile(
        game: &ValidatedGame,
        nodes: &[Node],
        boards: &[Vec<u8>],
        hands: &[Hands],
        context_kernel: &[usize],
    ) -> Option<Self> {
        let [width0, width1] = game.spec.ranges.each_ref().map(Vec::len);
        if width0 > MAX_WIDTH || width1 > MAX_WIDTH {
            return None;
        }
        let pair_count = width0 * width1;
        let mut keys = Vec::with_capacity(MAX_KERNELS);
        let mut matrix_ids = HashMap::with_capacity(MAX_KERNELS);
        let mut prepared_nodes = vec![NO_KERNEL; nodes.len()];
        let mut id = 0;
        while id < nodes.len() {
            let n = &nodes[id];
            if n.state.phase != Phase::Chance || n.offset != n.end_offset {
                id += 1;
                continue;
            }
            let board = &boards[n.context];
            let mut leaf = n.children[0];
            while nodes[leaf].state.phase == Phase::Chance {
                leaf = nodes[leaf].children[0];
            }
            let leaf = &nodes[leaf];
            debug_assert_eq!(leaf.state.phase, Phase::Showdown);
            // Chance has no decisions here. Every card in this betting
            // shape reaches showdown with the same chip settlement prices.
            let mut chips = [[0; 3]; 2];
            for (outcome, winner) in [Some(1), None, Some(0)].into_iter().enumerate() {
                let settlement = payoff::award(game, &leaf.state, winner);
                for p in 0..2 {
                    chips[p][outcome] = settlement.net_chips[p];
                }
            }
            let key = MatrixKey {
                context: n.context,
                chips,
            };
            if let Some(&cached) = matrix_ids.get(&key) {
                prepared_nodes[id] = cached;
            } else if keys.len() < MAX_KERNELS {
                let matrix = keys.len() as u8;
                prepared_nodes[id] = matrix;
                matrix_ids.insert(key, matrix);
                keys.push(key);
            }
            if prepared_nodes[id] != NO_KERNEL && board.len() == 3 {
                // A prepared flop runout never visits its turn chance
                // children. No need for a second copy under this history.
                id = nodes[*n.children.last().unwrap()].children.last().unwrap() + 1;
            } else {
                id += 1;
            }
        }
        if keys.is_empty() {
            return None;
        }
        let support = &hands[context_kernel[0]];
        let pairs: Vec<bool> = support.combos[0]
            .iter()
            .flat_map(|a| support.combos[1].iter().map(move |&b| !a.overlaps(b)))
            .collect();
        let mut counts = vec![[0; 3]; SLOT_COUNT * pair_count];
        for (context, board) in boards.iter().enumerate().filter(|(_, b)| b.len() == 5) {
            // The ordered context table has both a->b and b->a. Each goes
            // into its own turn slot and contributes once to the flop.
            let turn_slot = board[3] as usize * pair_count;
            let flop_slot = FLOP_SLOT * pair_count;
            let river = &hands[context_kernel[context]];
            for i in 0..width0 {
                let Some(a) = river.rank_if_valid(0, i) else {
                    continue;
                };
                for j in 0..width1 {
                    let pair = i * width1 + j;
                    if !pairs[pair] {
                        continue;
                    }
                    let Some(b) = river.rank_if_valid(1, j) else {
                        continue;
                    };
                    let outcome = match a.cmp(&b) {
                        std::cmp::Ordering::Less => 0,
                        std::cmp::Ordering::Equal => 1,
                        std::cmp::Ordering::Greater => 2,
                    };
                    counts[turn_slot + pair][outcome] += 1;
                    counts[flop_slot + pair][outcome] += 1;
                }
            }
        }
        let mut matrices = Vec::with_capacity(MAX_KERNELS);
        for key in keys {
            let mut rows = [vec![0.0; pair_count], vec![0.0; pair_count]];
            let slot = boards[key.context]
                .get(3)
                .map_or(FLOP_SLOT, |&turn| turn as usize);
            let prefix = &hands[context_kernel[key.context]];
            let expected_count = if slot == FLOP_SLOT {
                FLOP_RUNOUTS
            } else {
                TURN_RUNOUTS
            };
            let denominator = f64::from(expected_count) * game.spec.units_per_bb as f64;
            for i in 0..width0 {
                for j in 0..width1 {
                    let pair = i * width1 + j;
                    let outcomes: Outcomes = counts[slot * pair_count + pair];
                    let count = outcomes.iter().sum::<u16>();
                    let compatible = pairs[pair] && prefix.valid[0][i] && prefix.valid[1][j];
                    // If geometry stops exposing all and only legal runouts,
                    // the original traversal remains the safe fallback.
                    if count != if compatible { expected_count } else { 0 } {
                        return None;
                    }
                    if !compatible {
                        continue;
                    }
                    let average = |p: usize| {
                        outcomes
                            .into_iter()
                            .zip(key.chips[p])
                            .map(|(count, chips)| i128::from(count) * i128::from(chips))
                            .sum::<i128>() as f64
                            / denominator
                    };
                    rows[0][pair] = average(0);
                    rows[1][j * width0 + i] = average(1);
                }
            }
            matrices.push(rows);
        }
        Some(Self {
            nodes: prepared_nodes,
            matrices,
        })
    }

    pub(super) fn values(&self, id: usize, p: usize, opponent: &[f64], out: &mut [f64]) -> bool {
        let index = self.nodes[id];
        if index == NO_KERNEL {
            return false;
        }
        for (value, weights) in out
            .iter_mut()
            .zip(self.matrices[index as usize][p].chunks_exact(opponent.len()))
        {
            let weights = weights.as_chunks::<4>();
            let reach = opponent.as_chunks::<4>();
            // Four independent accumulators bound the dependency chain and
            // allow vectorization on the typical 32-combo row.
            let mut accum = [0.0; 4];
            for (weight, mass) in weights.0.iter().zip(reach.0) {
                for k in 0..4 {
                    accum[k] += weight[k] * mass[k];
                }
            }
            *value = weights
                .1
                .iter()
                .zip(reach.1)
                .fold(accum.into_iter().sum(), |sum, (weight, mass)| {
                    sum + weight * mass
                });
        }
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        cards::Combo,
        game::ComboWeight,
        river::{RiverSolve, SolveOptions, TrainingSchedule},
        rules::Size,
    };

    fn original_walk(solver: &RiverSolve, id: usize, p: usize, opponent: &[f64]) -> Vec<f64> {
        let node = &solver.nodes[id];
        if node.state.phase == Phase::Showdown {
            return solver
                .kernel(node.context)
                .values(p, opponent, node.payoffs[p], true);
        }
        assert_eq!(node.state.phase, Phase::Chance);
        let chance = (48 - node.state.board.len()) as f64;
        let mut out = vec![0.0; solver.game.spec.ranges[p].len()];
        for &child in &node.children {
            let kernel = solver.kernel(solver.nodes[child].context);
            let next: Vec<_> = opponent
                .iter()
                .zip(kernel.valid[1 - p].iter())
                .map(|(&reach, &valid)| if valid { reach / chance } else { 0.0 })
                .collect();
            for (value, child_value) in out.iter_mut().zip(original_walk(solver, child, p, &next)) {
                *value += child_value;
            }
        }
        out
    }

    #[test]
    fn ordered_runout_matrices_match_original_scalar_chance_walk() {
        let fixtures: serde_json::Value =
            serde_json::from_str(include_str!("../../../data/postflop/reference-v1.json")).unwrap();
        let mut spec: crate::GameSpec =
            serde_json::from_value(fixtures["fixtures"][0]["game"].clone()).unwrap();
        spec.board = vec![48, 37, 22];
        spec.stacks = [3000, 4200];
        spec.pot_before_street = 2001;
        spec.betting.max_raises = Some(0);
        for street in &mut spec.betting.streets {
            street.bets = [vec![Size::To { chips: 1000 }], vec![]];
            street.raises = [vec![], vec![]];
        }
        let make_range = |pairs: &[(u8, u8)]| {
            pairs
                .iter()
                .map(|&(a, b)| ComboWeight {
                    combo_key: Combo::new(a, b).key() as u16,
                    weight: 1.0,
                })
                .collect()
        };
        spec.ranges = [
            make_range(&[(51, 50), (18, 15), (42, 10)]),
            make_range(&[(51, 49), (15, 12), (9, 8), (19, 17), (42, 21)]),
        ];
        let solver = RiverSolve::with_schedule(
            spec,
            SolveOptions::default(),
            TrainingSchedule::WideFlopRunout,
        )
        .unwrap();
        let runouts = solver.training_runouts.as_ref().unwrap();
        let mut checked_streets = [0, 0];
        for (id, &matrix) in runouts.nodes.iter().enumerate() {
            if matrix == NO_KERNEL {
                continue;
            }
            checked_streets[solver.nodes[id].state.board.len() - 3] += 1;
            for p in 0..2 {
                let other_width = solver.game.spec.ranges[1 - p].len();
                let opponent: Vec<_> = (0..other_width)
                    .map(|i| {
                        if i % 3 == 1 {
                            1e-20
                        } else {
                            (i + 1) as f64 * 0.07
                        }
                    })
                    .collect();
                let reference = original_walk(&solver, id, p, &opponent);
                let mut actual = vec![0.0; reference.len()];
                assert!(runouts.values(id, p, &opponent, &mut actual));
                for (a, b) in actual.into_iter().zip(reference) {
                    assert!((a - b).abs() < 2e-12, "{id} {p} {a} {b}");
                }
            }
        }
        assert!(checked_streets.into_iter().all(|count| count > 0));
    }
}
