//! Exact conditional all-in runout payoff matrices used during training only.
use super::{kernel::Hands, tree::Node};
use crate::{game::ValidatedGame, payoff, rules::Phase};
use std::collections::HashMap;

mod compact;
#[cfg(feature = "parallel")]
pub(super) use compact::FlopRows;
pub(super) use compact::{compact_peak, COMPACT_WIDTH};

pub(super) const SMALL_WIDTH: usize = 32;
pub(super) const DENSE_WIDTH: usize = 128;
pub(super) const MAX_WIDTH: usize = 256;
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
    matrices: Matrices,
}

enum Matrices {
    Dense(Vec<[Vec<f64>; 2]>),
    Compact(Box<compact::Compact>),
}

// Above 128 hands the marginal plan can require more offsets per hand.
// Reserve these only on the extended path, for each unordered river board.
pub(super) fn extra_index_bytes(widths: [usize; 2]) -> usize {
    if widths.iter().any(|&n| n > DENSE_WIDTH) {
        8
    } else {
        0
    }
}

pub(super) fn peak(widths: [usize; 2], tree_nodes: u64) -> Option<u64> {
    if widths.iter().any(|&width| width > MAX_WIDTH) {
        return Some(0);
    }
    let mut bytes_per_pair =
        SLOT_COUNT * size_of::<Outcomes>() + MAX_KERNELS * 2 * size_of::<f64>();
    if widths.iter().any(|&width| width > SMALL_WIDTH) {
        bytes_per_pair += size_of::<bool>();
    }
    // The node index stores one byte per node. Payoff keys, map gaps, the
    // bounded lists of river kernel IDs and small-width compatibility flags
    // fit in the fixed allowance on both native and WASM.
    let indexes = extra_index_bytes(widths) * (widths[0] + widths[1]) * (49 * 48 / 2);
    tree_nodes.checked_add((indexes + widths[0] * widths[1] * bytes_per_pair + 32 * 1024) as u64)
}

fn count_turn(
    counts: &mut [Outcomes],
    rivers: &[u16],
    hands: &[Hands],
    compatible: &[bool],
    width: usize,
) {
    let mut live = [(0, 0); MAX_WIDTH];
    for &id in rivers {
        let river = &hands[usize::from(id)];
        let mut len = 0;
        for j in 0..width {
            if let Some(rank) = river.rank_if_valid(1, j) {
                live[len] = (j, rank);
                len += 1;
            }
        }
        for (i, (row, compatible)) in counts
            .chunks_exact_mut(width)
            .zip(compatible.chunks_exact(width))
            .enumerate()
        {
            let Some(a) = river.rank_if_valid(0, i) else {
                continue;
            };
            for &(j, b) in &live[..len] {
                if compatible[j] {
                    let outcome = usize::from(a >= b) + usize::from(a > b);
                    row[j][outcome] += 1;
                }
            }
        }
    }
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
        let mut rivers: [Vec<u16>; FLOP_SLOT] = std::array::from_fn(|_| Vec::with_capacity(48));
        for (context, board) in boards.iter().enumerate().filter(|(_, b)| b.len() == 5) {
            rivers[board[3] as usize].push(u16::try_from(context_kernel[context]).ok()?);
        }
        let mut counts = vec![[0; 3]; SLOT_COUNT * pair_count];
        let (turns, flop) = counts.split_at_mut(FLOP_SLOT * pair_count);
        let parallel = cfg!(feature = "parallel")
            && pair_count > SMALL_WIDTH * SMALL_WIDTH
            && super::layout::workers() > 0;
        #[cfg(feature = "parallel")]
        if parallel {
            use rayon::prelude::*;
            turns
                .par_chunks_exact_mut(pair_count)
                .zip(rivers.par_iter())
                .for_each(|(slot, rivers)| count_turn(slot, rivers, hands, &pairs, width1));
        }
        if !parallel {
            for (slot, rivers) in turns.chunks_exact_mut(pair_count).zip(&rivers) {
                count_turn(slot, rivers, hands, &pairs, width1);
            }
        }
        // An ordered runout contributes once to its turn and once to the
        // flop. Summing integer counts preserves both directions of each
        // final board and makes independent turn slots safe to count in parallel.
        if keys.iter().any(|key| boards[key.context].len() == 3) {
            for turn in turns.chunks_exact(pair_count) {
                for (total, &outcomes) in flop.iter_mut().zip(turn) {
                    for k in 0..3 {
                        total[k] += outcomes[k];
                    }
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
            matrices: Matrices::Dense(matrices),
        })
    }

    pub(super) fn compile_compact(
        game: &ValidatedGame,
        nodes: &[Node],
        boards: &[Vec<u8>],
        hands: &[Hands],
        context_kernel: &[usize],
    ) -> Option<Self> {
        let (nodes, matrices) =
            compact::Compact::compile(game, nodes, boards, hands, context_kernel)?;
        Some(Self {
            nodes,
            matrices: Matrices::Compact(Box::new(matrices)),
        })
    }

    #[cfg(feature = "parallel")]
    pub(super) fn flop_rows(&self, id: usize, p: usize) -> Option<FlopRows<'_>> {
        let Matrices::Compact(matrices) = &self.matrices else {
            return None;
        };
        let index = self.nodes[id];
        if index == NO_KERNEL {
            return None;
        }
        matrices.flop_rows(usize::from(index), p)
    }

    pub(super) fn values_at(
        &self,
        id: usize,
        p: usize,
        opponent: &[f64],
        out: &mut [f64],
        prefix: &Hands,
    ) -> bool {
        let Matrices::Compact(matrices) = &self.matrices else {
            return self.values(id, p, opponent, out);
        };
        let index = self.nodes[id];
        if index == NO_KERNEL {
            return false;
        }
        matrices.values(index as usize, p, opponent, out, prefix);
        true
    }

    pub(super) fn values_cycle_at(
        &self,
        id: usize,
        p: usize,
        opponent: &[f64],
        out: &mut [f64],
        prefix: &Hands,
    ) -> bool {
        if let Matrices::Compact(matrices) = &self.matrices {
            let index = self.nodes[id];
            if index != NO_KERNEL
                && matrices.sparse_turn_values(index as usize, p, opponent, out, prefix)
            {
                return true;
            }
        }
        self.values_at(id, p, opponent, out, prefix)
    }

    pub(super) fn values(&self, id: usize, p: usize, opponent: &[f64], out: &mut [f64]) -> bool {
        let index = self.nodes[id];
        if index == NO_KERNEL {
            return false;
        }
        let Matrices::Dense(matrices) = &self.matrices else {
            return false;
        };
        let (reach, tail) = opponent.as_chunks::<4>();
        let mut live = [0; MAX_WIDTH / 4];
        let mut len = 0;
        if opponent.len() > SMALL_WIDTH {
            for (j, mass) in reach.iter().enumerate() {
                if mass.iter().any(|&w| w != 0.0) {
                    live[len] = j;
                    len += 1;
                }
            }
        }
        let sparse = opponent.len() > SMALL_WIDTH && len < reach.len() / 2;
        for (value, weights) in out
            .iter_mut()
            .zip(matrices[index as usize][p].chunks_exact(opponent.len()))
        {
            let (weights, trailing) = weights.as_chunks::<4>();
            // Four independent accumulators bound the dependency chain and
            // allow vectorization. Adding a zero product to an accumulator
            // starting at +0.0 leaves its bits unchanged.
            let mut accum = [0.0; 4];
            if sparse {
                for &j in &live[..len] {
                    let weight = &weights[j];
                    let mass = &reach[j];
                    for k in 0..4 {
                        accum[k] += weight[k] * mass[k];
                    }
                }
            } else {
                for (weight, mass) in weights.iter().zip(reach) {
                    for k in 0..4 {
                        accum[k] += weight[k] * mass[k];
                    }
                }
            }
            *value = trailing
                .iter()
                .zip(tail)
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
        cards::{all_combos, Combo},
        game::ComboWeight,
        river::{layout, RiverSolve, SolveOptions, TrainingSchedule, WIDE_FLOP_EXTENDED_ALGORITHM},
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

    fn test_game() -> crate::GameSpec {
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
        spec
    }

    #[cfg(feature = "parallel")]
    #[test]
    fn batched_flop_jobs_match_serial_rows_with_a_separate_discount_pass() {
        use crate::rules::Size;
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(3)
            .build()
            .unwrap();
        pool.install(|| {
            // Three histories use one queue. A fourth forces collection to
            // fall back without changing any of the already collected rows.
            for extra_bet in [false, true] {
                let mut game = test_game();
                game.betting.streets[0].bets[1].push(Size::To { chips: 1000 });
                if extra_bet {
                    game.betting.streets[0].bets[0].push(Size::To { chips: 2000 });
                }
                game.ranges[0].push(ComboWeight {
                    combo_key: Combo::new(21, 23).key() as u16,
                    weight: 0.35,
                });
                let make = || {
                    RiverSolve::with_schedule(
                        game.clone(),
                        SolveOptions::default(),
                        TrainingSchedule::WideFlopBatchedExtended,
                    )
                    .unwrap()
                };
                let mut parallel = make();
                let mut serial = make();
                assert!(!serial.parallel_scratch.is_empty());
                serial.parallel_scratch.clear();
                let mut scratch = std::mem::take(&mut serial.scratch);
                for i in 1..=4 {
                    parallel.step(1).unwrap();
                    for p in 0..2 {
                        let width = serial.game.spec.ranges[p].len();
                        serial.train(
                            0,
                            p,
                            &vec![1.0; width],
                            &serial.priors(1 - p),
                            &mut vec![0.0; width],
                            &mut scratch,
                            None,
                            None,
                        );
                    }
                    let t = f64::from(i);
                    let power = t * (1.0 + (t / 16.0).powi(2));
                    for n in &serial.nodes {
                        let Some(actor) = n.state.to_act else {
                            continue;
                        };
                        let width = serial.game.spec.ranges[actor as usize].len();
                        let rows = n.offset..n.offset + width * n.actions.len();
                        let negative = if n.state.street_bets[0] == n.state.street_bets[1] {
                            0.5
                        } else {
                            0.9
                        };
                        for r in &mut serial.regrets[rows.clone()] {
                            *r *= if *r >= 0.0 {
                                power / (power + 1.0)
                            } else {
                                negative
                            };
                        }
                        for a in &mut serial.average[rows] {
                            *a *= (t / (t + 1.0)).powi(4);
                        }
                    }
                    for (actual, expected) in [
                        (&parallel.regrets, &serial.regrets),
                        (&parallel.average, &serial.average),
                    ] {
                        assert_eq!(actual.len(), expected.len());
                        assert_eq!(
                            actual
                                .iter()
                                .zip(expected)
                                .position(|(a, b)| a.to_bits() != b.to_bits()),
                            None,
                            "first mismatched cell at step {i}, extra bet {extra_bet}"
                        );
                    }
                }
            }
        });
    }

    #[test]
    fn ordered_runout_matrices_match_original_scalar_chance_walk() {
        let mut spec = test_game();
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

    fn asymmetric_game(widths: [usize; 2]) -> crate::GameSpec {
        let mut spec = test_game();
        for street in &mut spec.betting.streets {
            street.bets = [vec![], vec![]];
        }
        let combos: Vec<_> = all_combos()
            .into_iter()
            .filter(|c| c.cards().iter().all(|card| !spec.board.contains(card)))
            .collect();
        spec.ranges = std::array::from_fn(|p| {
            (0..widths[p])
                .map(|i| ComboWeight {
                    combo_key: combos[((i + p * 17) * 313) % combos.len()].key() as u16,
                    weight: 1.0 + (i % 7) as f64,
                })
                .collect()
        });
        spec
    }

    fn check_asymmetric_runouts(solver: &RiverSolve) {
        let runouts = solver.training_runouts.as_ref().unwrap();
        for prefix in [3, 4] {
            let (id, _) = runouts
                .nodes
                .iter()
                .enumerate()
                .find(|&(id, &matrix)| {
                    matrix != NO_KERNEL && solver.nodes[id].state.board.len() == prefix
                })
                .unwrap();
            for p in 0..2 {
                let own = solver.game.spec.ranges[p].len();
                let other = solver.game.spec.ranges[1 - p].len();
                for sparse in [false, true] {
                    let reach: Vec<_> = (0..other)
                        .map(|j| {
                            if !sparse || j % 29 == 0 {
                                (j % 7 + 1) as f64 / other as f64
                            } else {
                                -0.0
                            }
                        })
                        .collect();
                    let expected = original_walk(solver, id, p, &reach);
                    let mut actual = vec![0.0; own];
                    assert!(runouts.values(id, p, &reach, &mut actual));
                    for (a, b) in actual.into_iter().zip(expected) {
                        assert!((a - b).abs() < 2e-11, "{prefix} {p} {sparse} {a} {b}");
                    }
                }
            }
        }
    }

    #[test]
    fn wide_asymmetric_runouts_match_the_original_walk_with_dense_and_sparse_reach() {
        let solver = RiverSolve::with_schedule(
            asymmetric_game([64, DENSE_WIDTH]),
            SolveOptions::default(),
            TrainingSchedule::WideFlopDense,
        )
        .unwrap();
        check_asymmetric_runouts(&solver);
    }

    #[test]
    fn compact_runouts_match_the_original_walk_with_odd_and_even_pots() {
        for symmetric in [false, true] {
            for odd in [false, true] {
                let mut game = asymmetric_game([9, 13]);
                game.pot_before_street = 2000 + u64::from(odd);
                if symmetric {
                    game.ranges[1] = game.ranges[0].clone();
                }
                let solver = RiverSolve::new(game, SolveOptions::default()).unwrap();
                let runouts = Runouts::compile_compact(
                    &solver.game,
                    &solver.nodes,
                    &solver.boards,
                    &solver.hands,
                    &solver.context_kernel,
                )
                .unwrap();
                for prefix in [3, 4] {
                    let (id, _) = runouts
                        .nodes
                        .iter()
                        .enumerate()
                        .find(|&(id, &matrix)| {
                            matrix != NO_KERNEL && solver.nodes[id].state.board.len() == prefix
                        })
                        .unwrap();
                    let hands = solver.kernel(solver.nodes[id].context);
                    for p in 0..2 {
                        let other = solver.game.spec.ranges[1 - p].len();
                        for sparse in [false, true] {
                            let reach: Vec<_> = (0..other)
                                .map(|j| match (sparse, j % 4) {
                                    (_, 0) => 1e-20,
                                    (true, 1) => 0.7,
                                    (true, _) => 0.0,
                                    (false, _) => (j + 1) as f64 * 0.07,
                                })
                                .collect();
                            let expected = original_walk(&solver, id, p, &reach);
                            let mut actual = vec![0.0; expected.len()];
                            assert!(runouts.values_at(id, p, &reach, &mut actual, hands));
                            #[cfg(feature = "parallel")]
                            {
                                let rows = runouts.flop_rows(id, p);
                                assert_eq!(
                                    rows.is_some(),
                                    prefix == 3 && (symmetric || !odd || p == 0)
                                );
                                if let Some(rows) = rows {
                                    let mut split = vec![0.0; actual.len()];
                                    hands.masses_into(p, &reach, &mut split);
                                    for (i, chunk) in split.chunks_mut(4).enumerate() {
                                        rows.price(&reach, i * 4, chunk);
                                    }
                                    for (a, b) in split.iter().zip(&actual) {
                                        assert_eq!(a.to_bits(), b.to_bits());
                                    }
                                }
                            }
                            for (a, b) in actual.into_iter().zip(expected) {
                                assert!(
                                    (a - b).abs() < 2e-11,
                                    "symmetric={symmetric} odd={odd} prefix={prefix} p={p} sparse={sparse}: {a} != {b}"
                                );
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn sparse_turn_runouts_preserve_the_original_reduction() {
        for (symmetric, odd) in [(false, false), (true, false), (false, true)] {
            let mut game = asymmetric_game([57, 67]);
            game.pot_before_street = 2000 + u64::from(odd);
            if symmetric {
                game.ranges[1] = game.ranges[0].clone();
            }
            let solver = RiverSolve::new(game, SolveOptions::default()).unwrap();
            let runouts = Runouts::compile_compact(
                &solver.game,
                &solver.nodes,
                &solver.boards,
                &solver.hands,
                &solver.context_kernel,
            )
            .unwrap();
            let (id, &matrix) = runouts
                .nodes
                .iter()
                .enumerate()
                .find(|&(id, &matrix)| {
                    matrix != NO_KERNEL && solver.nodes[id].state.board.len() == 4
                })
                .unwrap();
            let Matrices::Compact(matrices) = &runouts.matrices else {
                unreachable!()
            };
            let prefix = solver.kernel(solver.nodes[id].context);
            for p in 0..2 {
                let width = solver.game.spec.ranges[1 - p].len();
                for reach in [
                    vec![0.0; width],
                    (0..width)
                        .map(|j| match j {
                            0 => 0.7,
                            1 => 1e-18,
                            j if j >= width - 2 => (j + 1) as f64 * 0.003,
                            _ => 0.0,
                        })
                        .collect(),
                    vec![0.01; width],
                ] {
                    let mut previous = vec![0.0; solver.game.spec.ranges[p].len()];
                    let mut sparse = previous.clone();
                    assert!(runouts.values_at(id, p, &reach, &mut previous, prefix));
                    let active = reach.iter().filter(|&&w| w != 0.0).count();
                    assert_eq!(
                        matrices.sparse_turn_values(
                            matrix as usize,
                            p,
                            &reach,
                            &mut sparse,
                            prefix
                        ),
                        active == 0 || (!odd && active * 8 < width)
                    );
                    assert!(runouts.values_cycle_at(id, p, &reach, &mut sparse, prefix));
                    for (&a, &b) in previous.iter().zip(&sparse) {
                        assert_eq!(
                            a.to_bits(),
                            b.to_bits(),
                            "symmetric={symmetric} odd={odd} p={p} active={active}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn runout_schedules_keep_their_table_width_limits() {
        let schedules = [
            TrainingSchedule::WideFlopRunout,
            TrainingSchedule::WideFlopDense,
            TrainingSchedule::WideFlopExtended,
            TrainingSchedule::WideFlopBatched,
            TrainingSchedule::WideFlopBatchedExtended,
            TrainingSchedule::WideFlopSeeded,
        ];
        for (width, expected) in [
            (32, [true, true, true, true, true, true]),
            (33, [false, true, true, true, true, true]),
            (128, [false, true, true, true, true, true]),
            (129, [false, false, true, false, true, true]),
            (256, [false, false, true, false, true, true]),
            (257, [false, false, false, false, false, false]),
        ] {
            let game = asymmetric_game([16, width]).validate().unwrap();
            assert_eq!(
                schedules.map(|schedule| schedule.uses_tables(&game)),
                expected
            );
        }
    }

    #[test]
    fn extended_batch_preflight_includes_wide_indexes_and_runouts() {
        let widths = [129, 256];
        let mut request = serde_json::json!({
            "game": asymmetric_game(widths),
            "trainingSchedule": "wide-flop-batched",
        });
        let workers = layout::workers();
        let legacy = RiverSolve::plan(&request.to_string(), workers).unwrap();
        request["trainingSchedule"] = "wide-flop-batched-extended".into();
        let extended = RiverSolve::plan(&request.to_string(), workers).unwrap();
        assert_eq!(legacy.game_key, extended.game_key);
        assert_eq!(legacy.maximum_private_rows, extended.maximum_private_rows);
        assert_eq!(
            extended.estimated_peak_bytes - legacy.estimated_peak_bytes,
            peak(widths, extended.public_nodes_upper_bound).unwrap(),
        );
        request["options"] = serde_json::to_value(SolveOptions {
            memory_budget_bytes: extended.estimated_peak_bytes - 1,
            ..SolveOptions::default()
        })
        .unwrap();
        assert!(
            !RiverSolve::plan(&request.to_string(), workers)
                .unwrap()
                .fits
        );
        assert_eq!(
            RiverSolve::from_json(&request.to_string())
                .err()
                .unwrap()
                .code,
            "memory-budget",
        );
    }

    #[test]
    fn extended_runouts_match_exact_chance_and_are_included_in_preflight() {
        let widths = [129, 256];
        let game = asymmetric_game(widths);
        let mut request = serde_json::json!({
            "game": game,
            "trainingSchedule": "wide-flop-dense",
        });
        let workers = layout::workers();
        let dense = RiverSolve::plan(&request.to_string(), workers).unwrap();
        request["trainingSchedule"] = "wide-flop-extended".into();
        let extended = RiverSolve::plan(&request.to_string(), workers).unwrap();
        assert_eq!(dense.game_key, extended.game_key);
        assert_eq!(
            extended.estimated_peak_bytes - dense.estimated_peak_bytes,
            peak(widths, extended.public_nodes_upper_bound).unwrap()
        );
        assert!(extended.estimated_peak_bytes > dense.estimated_peak_bytes);
        assert!(extended.fits);

        let mut options = SolveOptions::default();
        options.memory_budget_bytes = extended.estimated_peak_bytes - 1;
        request["options"] = serde_json::to_value(options).unwrap();
        assert!(
            !RiverSolve::plan(&request.to_string(), workers)
                .unwrap()
                .fits
        );
        assert_eq!(
            RiverSolve::from_json(&request.to_string())
                .err()
                .unwrap()
                .code,
            "memory-budget"
        );

        request.as_object_mut().unwrap().remove("options");
        let mut solver = RiverSolve::from_json(&request.to_string()).unwrap();
        check_asymmetric_runouts(&solver);
        solver.step(1).unwrap();
        let with_tables = solver.check().unwrap();
        assert_eq!(with_tables.algorithm, WIDE_FLOP_EXTENDED_ALGORITHM);
        assert_eq!(
            with_tables.estimated_peak_bytes,
            extended.estimated_peak_bytes
        );
        solver.training_runouts = None;
        let without_tables = solver.check().unwrap();
        assert_eq!(with_tables.strategy_key, without_tables.strategy_key);
        assert_eq!(
            serde_json::to_value(with_tables.quality).unwrap(),
            serde_json::to_value(without_tables.quality).unwrap()
        );
    }
}
