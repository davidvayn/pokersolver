//! Integer all-in outcomes shared by every betting history on the same board.
use super::{ChipPayoffs, MatrixKey, FLOP_RUNOUTS, FLOP_SLOT, NO_KERNEL, SLOT_COUNT, TURN_RUNOUTS};
use crate::{game::ValidatedGame, payoff, rules::Phase};
use std::{collections::HashMap, ops::Neg};

use super::{Hands, Node};

pub(in crate::river) const COMPACT_WIDTH: usize = 49 * 48 / 2;
const NO_RIVER: u16 = u16::MAX;
const MAX_PRICES: usize = NO_KERNEL as usize;

pub(in crate::river) fn compact_peak(widths: [usize; 2], tree_nodes: u64) -> Option<u64> {
    if widths
        .iter()
        .any(|&width| width == 0 || width > COMPACT_WIDTH)
    {
        return Some(0);
    }
    // At most two i8 counts per turn and two i16 counts on the flop. The
    // 64 KiB allowance covers the settlement keys/map, vector headers and
    // bounded river indices. No private-pair allocation is used as scratch.
    let count_bytes = (49 * 2 * size_of::<i8>() + 2 * size_of::<i16>()) as u64;
    tree_nodes.checked_add((widths[0] * widths[1]) as u64 * count_bytes + 64 * 1024)
}

struct Prices {
    slot: usize,
    players: [Price; 2],
}

struct Price {
    baseline: f64,
    net: f64,
    ties: f64,
}

impl Prices {
    fn new(slot: usize, chips: ChipPayoffs, units_per_bb: u32) -> Self {
        let runouts = if slot == FLOP_SLOT {
            FLOP_RUNOUTS
        } else {
            TURN_RUNOUTS
        };
        let bb = 2.0 * units_per_bb as f64;
        let denominator = f64::from(runouts) * bb;
        let players = std::array::from_fn(|p| {
            let [loss, tie, win] = if p == 0 {
                chips[p]
            } else {
                [chips[p][2], chips[p][1], chips[p][0]]
            };
            let sum = win + loss;
            Price {
                baseline: sum as f64 / bb,
                net: (win - loss) as f64 / denominator,
                // Preserve the odd chip awarded to seat 0 on a split pot.
                ties: (2 * tie - sum) as f64 / denominator,
            }
        });
        Self { slot, players }
    }
}

struct Counts<T> {
    net: [Vec<T>; 2],
    ties: Vec<T>,
}

impl<T: Copy + Default> Counts<T> {
    fn empty(pairs: usize, ties: bool) -> Self {
        Self {
            net: [vec![T::default(); pairs], Vec::new()],
            ties: if ties {
                vec![T::default(); pairs]
            } else {
                Vec::new()
            },
        }
    }
}

impl<T: Copy + Default + Neg<Output = T>> Counts<T> {
    fn finish(&mut self, support: &Hands, transpose: bool) {
        let [first, second] = &mut self.net;
        let [width0, width1] = support.combos.each_ref().map(Vec::len);
        if transpose {
            second.resize(first.len(), T::default());
        }
        for (i, (a, row)) in support.combos[0]
            .iter()
            .zip(first.chunks_exact_mut(width1))
            .enumerate()
        {
            for (j, (b, count)) in support.combos[1].iter().zip(row).enumerate() {
                if a.overlaps(*b) {
                    *count = T::default();
                    if !self.ties.is_empty() {
                        self.ties[i * width1 + j] = T::default();
                    }
                }
                if transpose {
                    second[j * width0 + i] = -*count;
                }
            }
        }
    }
}

pub(super) struct Compact {
    turns: [Option<Counts<i8>>; FLOP_SLOT],
    flop: Option<Counts<i16>>,
    prices: Vec<Prices>,
    symmetric_support: bool,
}

impl Compact {
    pub(super) fn compile(
        game: &ValidatedGame,
        nodes: &[Node],
        boards: &[Vec<u8>],
        hands: &[Hands],
        context_kernel: &[usize],
    ) -> Option<(Vec<u8>, Self)> {
        let root: &[u8; 3] = game.spec.board.as_slice().try_into().ok()?;
        let widths = game.spec.ranges.each_ref().map(Vec::len);
        if widths
            .iter()
            .any(|&width| width == 0 || width > COMPACT_WIDTH)
        {
            return None;
        }
        let pair_count = widths[0] * widths[1];
        let mut river_ids = [[NO_RIVER; FLOP_SLOT]; FLOP_SLOT];
        let mut river_masks = [0u64; FLOP_SLOT];
        for (id, board) in boards.iter().enumerate() {
            if let [_, _, _, turn, river] = board.as_slice() {
                let (t, r) = (*turn as usize, *river as usize);
                let kernel = u16::try_from(context_kernel[id]).ok()?;
                if kernel == NO_RIVER || river_ids[t][r] != NO_RIVER {
                    return None;
                }
                river_ids[t][r] = kernel;
                river_masks[t] |= 1 << r;
            }
        }
        let turn_mask = river_masks
            .iter()
            .enumerate()
            .fold(0, |mask, (t, &rivers)| mask | (u64::from(rivers != 0) << t));

        let mut requested = [false; SLOT_COUNT];
        let mut prepared_nodes = vec![NO_KERNEL; nodes.len()];
        let mut prices = Vec::new();
        let mut price_ids = HashMap::new();
        let mut id = 0;
        while let Some(n) = nodes.get(id) {
            if n.state.phase != Phase::Chance || n.offset != n.end_offset {
                id += 1;
                continue;
            }
            let board = &boards[n.context];
            if !complete_runout(n, nodes, boards, turn_mask, &river_masks) {
                return None;
            }
            let mut leaf = n.children[0];
            while nodes[leaf].state.phase == Phase::Chance {
                leaf = nodes[leaf].children[0];
            }
            let mut chips = [[0; 3]; 2];
            for (outcome, winner) in [Some(1), None, Some(0)].into_iter().enumerate() {
                let settled = payoff::award(game, &nodes[leaf].state, winner);
                for (values, net) in chips.iter_mut().zip(settled.net_chips) {
                    values[outcome] = net;
                }
            }
            let key = MatrixKey {
                context: n.context,
                chips,
            };
            if let Some(&index) = price_ids.get(&key) {
                prepared_nodes[id] = index;
            } else if prices.len() < MAX_PRICES {
                let slot = board.get(3).map_or(FLOP_SLOT, |&turn| turn as usize);
                prepared_nodes[id] = prices.len() as u8;
                price_ids.insert(key, prices.len() as u8);
                prices.push(Prices::new(slot, chips, game.spec.units_per_bb));
                requested[slot] = true;
            }
            id = if prepared_nodes[id] != NO_KERNEL && board.len() == 3 {
                nodes[*n.children.last()?].children.last()? + 1
            } else {
                id + 1
            };
        }

        if prices.is_empty() {
            return None;
        }
        // A compatible private deal has exactly 44 river arrivals on the turn
        // and 45*44 ordered arrivals on the flop. Every omitted public board
        // must be impossible for the whole joint range, which proves these
        // denominators without another private-pair counts buffer.
        for (turn, ids) in river_ids.iter().enumerate() {
            if root.contains(&(turn as u8)) || !(requested[turn] || requested[FLOP_SLOT]) {
                continue;
            }
            for (river, &kernel) in ids.iter().enumerate() {
                if kernel == NO_RIVER
                    && river != turn
                    && !root.contains(&(river as u8))
                    && game.has_compatible_deal(&[
                        root[0],
                        root[1],
                        root[2],
                        turn as u8,
                        river as u8,
                    ])
                {
                    return None;
                }
            }
        }

        let ties = prices.iter().any(|prices| prices.players[0].ties != 0.0);
        let support = &hands[context_kernel[0]];
        let symmetric_support = support.combos[0] == support.combos[1];
        let transpose = !symmetric_support && !ties;
        let mut turns = std::array::from_fn(|_| None);
        let count = |turn, slot: &mut Option<Counts<i8>>| {
            if river_masks[turn] != 0 && (requested[turn] || requested[FLOP_SLOT]) {
                let mut counts = Counts::empty(pair_count, ties);
                count_turn(&mut counts, &river_ids[turn], hands, widths[1]);
                *slot = Some(counts);
            }
        };
        let parallel = cfg!(feature = "parallel")
            && pair_count > super::SMALL_WIDTH * super::SMALL_WIDTH
            && super::super::layout::workers() > 0;
        #[cfg(feature = "parallel")]
        if parallel {
            use rayon::prelude::*;
            turns
                .par_iter_mut()
                .enumerate()
                .for_each(|(turn, slot)| count(turn, slot));
        }
        if !parallel {
            for (turn, slot) in turns.iter_mut().enumerate() {
                count(turn, slot);
            }
        }

        let flop = requested[FLOP_SLOT].then(|| {
            let mut counts = Counts::<i16>::empty(pair_count, ties);
            for turn in turns.iter().flatten() {
                for (sum, &net) in counts.net[0].iter_mut().zip(&turn.net[0]) {
                    *sum += i16::from(net);
                }
                for (sum, &ties) in counts.ties.iter_mut().zip(&turn.ties) {
                    *sum += i16::from(ties);
                }
            }
            counts.finish(support, transpose);
            counts
        });
        let finish = |turn, slot: &mut Option<Counts<i8>>| {
            if requested[turn] {
                if let Some(counts) = slot {
                    counts.finish(support, transpose);
                }
            } else {
                *slot = None;
            }
        };
        #[cfg(feature = "parallel")]
        if parallel {
            use rayon::prelude::*;
            turns
                .par_iter_mut()
                .enumerate()
                .for_each(|(turn, slot)| finish(turn, slot));
        }
        if !parallel {
            for (turn, slot) in turns.iter_mut().enumerate() {
                finish(turn, slot);
            }
        }
        Some((
            prepared_nodes,
            Self {
                turns,
                flop,
                prices,
                symmetric_support,
            },
        ))
    }

    #[cfg(feature = "parallel")]
    pub(super) fn flop_rows(&self, index: usize, p: usize) -> Option<FlopRows<'_>> {
        let prices = &self.prices[index];
        if prices.slot != FLOP_SLOT {
            return None;
        }
        let counts = self.flop.as_ref()?;
        let net = &counts.net[if self.symmetric_support { 0 } else { p }];
        // The odd-pot asymmetric transpose path needs its original traversal.
        if net.is_empty() {
            return None;
        }
        let price = &prices.players[p];
        Some(FlopRows {
            net,
            ties: (price.ties != 0.0).then_some(&counts.ties),
            price,
        })
    }

    pub(super) fn values(
        &self,
        index: usize,
        p: usize,
        opponent: &[f64],
        out: &mut [f64],
        prefix: &Hands,
    ) {
        let prices = &self.prices[index];
        let price = &prices.players[p];
        prefix.masses_into(p, opponent, out);
        if prices.slot == FLOP_SLOT {
            self.flop
                .as_ref()
                .unwrap()
                .values(p, opponent, price, out, self.symmetric_support);
        } else {
            self.turns[prices.slot].as_ref().unwrap().values(
                p,
                opponent,
                price,
                out,
                self.symmetric_support,
            );
        }
    }

    pub(super) fn sparse_turn_values(
        &self,
        index: usize,
        p: usize,
        opponent: &[f64],
        out: &mut [f64],
        prefix: &Hands,
    ) -> bool {
        let prices = &self.prices[index];
        let price = &prices.players[p];
        let Some(counts) = self.turns.get(prices.slot).and_then(Option::as_ref) else {
            return false;
        };
        let mut live = [0; COMPACT_WIDTH / 8];
        let limit = opponent.len().saturating_sub(1) / 8;
        let mut active = 0;
        for (j, &weight) in opponent.iter().enumerate() {
            if weight != 0.0 {
                if active == limit {
                    return false;
                }
                live[active] = j;
                active += 1;
            }
        }
        if active == 0 {
            out.fill(0.0);
            return true;
        }

        // The other seat's contiguous row is the negated transpose of ours.
        // Ties use a separate unsigned matrix and the ordinary pricing path.
        let net = &counts.net[if self.symmetric_support { 0 } else { 1 - p }];
        if !counts.ties.is_empty() || net.len() != opponent.len() * out.len() {
            return false;
        }
        prefix.masses_into(p, opponent, out);
        price_sparse_turn_rows(net, opponent, &live[..active], price, out);
        true
    }
}

fn price_sparse_turn_rows(
    net: &[i8],
    opponent: &[f64],
    live: &[usize],
    price: &Price,
    out: &mut [f64],
) {
    const BLOCK: usize = 128;
    let width = out.len();
    let tail_start = opponent.len() - opponent.len() % 4;
    let (bulk, tail) = live.split_at(live.partition_point(|&j| j < tail_start));
    for (block, masses) in out.chunks_mut(BLOCK).enumerate() {
        let start = block * BLOCK;
        let mut sums = [[0.0; BLOCK]; 4];
        // The four chains and the trailing additions match the ordinary dot
        // product. Each inner loop has independent f64 lanes for vectorization.
        for &j in bulk {
            let row = j * width + start;
            let weight = -opponent[j];
            for (sum, &count) in sums[j % 4].iter_mut().zip(&net[row..row + masses.len()]) {
                *sum += f64::from(count) * weight;
            }
        }
        for (i, value) in masses.iter_mut().enumerate() {
            if *value == 0.0 {
                continue;
            }
            let dot = sums.each_ref().map(|lane| lane[i]).into_iter().sum::<f64>();
            let dot = tail.iter().fold(dot, |sum, &j| {
                sum + f64::from(net[j * width + start + i]) * -opponent[j]
            });
            *value = *value * price.baseline + dot * price.net + 0.0 * price.ties;
        }
    }
}

// A prepared flop matrix can price independent contiguous own-hand rows.
// Every row still scans the complete opposing reach in the original order.
#[cfg(feature = "parallel")]
#[derive(Clone, Copy)]
pub(in crate::river) struct FlopRows<'a> {
    net: &'a [i16],
    ties: Option<&'a [i16]>,
    price: &'a Price,
}

#[cfg(feature = "parallel")]
impl FlopRows<'_> {
    pub(in crate::river) fn price(self, opponent: &[f64], first: usize, out: &mut [f64]) {
        let start = first * opponent.len();
        let end = start + out.len() * opponent.len();
        price_rows(
            &self.net[start..end],
            self.ties.map(|ties| &ties[start..end]),
            opponent,
            self.price,
            out,
        );
    }
}

fn complete_runout(
    node: &Node,
    nodes: &[Node],
    boards: &[Vec<u8>],
    turn_mask: u64,
    river_masks: &[u64; FLOP_SLOT],
) -> bool {
    let board = &boards[node.context];
    let expected = match board.as_slice() {
        [_, _, _] => turn_mask,
        [_, _, _, turn] => river_masks[*turn as usize],
        _ => return false,
    };
    if expected == 0 || node.children.len() != expected.count_ones() as usize {
        return false;
    }
    let mut remaining = expected;
    for &child in &node.children {
        let child = &nodes[child];
        let next = &boards[child.context];
        let Some((&card, prefix)) = next.split_last() else {
            return false;
        };
        let bit = 1 << card;
        if prefix != board.as_slice() || remaining & bit == 0 {
            return false;
        }
        remaining ^= bit;
        let valid = if next.len() == 4 {
            child.state.phase == Phase::Chance
                && complete_runout(child, nodes, boards, turn_mask, river_masks)
        } else {
            child.state.phase == Phase::Showdown
        };
        if !valid {
            return false;
        }
    }
    true
}

fn count_turn(counts: &mut Counts<i8>, rivers: &[u16; FLOP_SLOT], hands: &[Hands], width: usize) {
    let mut ranks = [0; COMPACT_WIDTH];
    let mut net_delta = [0i8; COMPACT_WIDTH];
    let mut tie_delta = [0i8; COMPACT_WIDTH];
    let ranks = &mut ranks[..width];
    let net_delta = &mut net_delta[..width];
    let tie_delta = &mut tie_delta[..width];
    let track_ties = !counts.ties.is_empty();
    for &kernel in rivers.iter().filter(|&&id| id != NO_RIVER) {
        let board = &hands[kernel as usize];
        for (j, rank) in ranks.iter_mut().enumerate() {
            *rank = board.rank_if_valid(1, j).map_or(0, |rank| rank + 1);
        }
        // Equal strengths have the same outcome against every opponent rank
        // on this board. Apply the outcome to each concrete row so deck
        // removal here and the private blockers in finish stay combo-specific.
        for (rank, own) in board.rank_groups(0) {
            let a = rank + 1;
            for (delta, &b) in net_delta.iter_mut().zip(ranks.iter()) {
                *delta = (i8::from(a > b) - i8::from(a < b)) * i8::from(b != 0);
            }
            if track_ties {
                for (delta, &b) in tie_delta.iter_mut().zip(ranks.iter()) {
                    *delta = i8::from(a == b);
                }
            }
            for i in own {
                let row = i * width..(i + 1) * width;
                for (net, &delta) in counts.net[0][row.clone()].iter_mut().zip(net_delta.iter()) {
                    *net += delta;
                }
                if track_ties {
                    for (ties, &delta) in counts.ties[row].iter_mut().zip(tie_delta.iter()) {
                        *ties += delta;
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{cards::all_combos, game::ComboWeight, river::kernel::Support, GameSpec};
    use std::{cmp::Ordering, sync::Arc};

    #[test]
    fn grouped_runouts_match_each_full_support_pair_with_fewer_rank_comparisons() {
        let data: serde_json::Value =
            serde_json::from_str(include_str!("../../../../data/postflop/reference-v1.json"))
                .unwrap();
        let mut game: GameSpec =
            serde_json::from_value(data["fixtures"][0]["game"].clone()).unwrap();
        game.board = vec![0, 4, 10];
        game.ranges = std::array::from_fn(|p| {
            all_combos()
                .into_iter()
                .map(|combo| ComboWeight {
                    combo_key: combo.key() as u16,
                    weight: (1 + (combo.key() + p * 11) % 23) as f64,
                })
                .collect()
        });
        let support = Arc::new(Support::new(&game.validate().unwrap()));
        let hands: Vec<_> = [12, 15, 20, 48]
            .into_iter()
            .map(|river| Hands::new(support.clone(), &[0, 4, 10, 8, river]))
            .collect();
        let width = support.combos[0].len();
        assert_eq!(width, COMPACT_WIDTH);
        let mut rivers = [NO_RIVER; FLOP_SLOT];
        for (i, card) in [12, 15, 20, 48].into_iter().enumerate() {
            rivers[card] = i as u16;
        }
        let groups = hands
            .iter()
            .map(|board| board.rank_groups(0).count())
            .sum::<usize>();
        let own_rows = hands
            .iter()
            .map(|board| board.valid[0].iter().filter(|&&b| b).count())
            .sum::<usize>();
        assert!(
            groups * 4 < own_rows,
            "river rank comparisons: {} grouped / {} uncompressed",
            groups * width,
            own_rows * width
        );

        let mut expected = Counts::<i8>::empty(width * width, true);
        for board in &hands {
            for (i, row) in expected.net[0].chunks_exact_mut(width).enumerate() {
                let Some(a) = board.rank_if_valid(0, i) else {
                    continue;
                };
                for (j, net) in row.iter_mut().enumerate() {
                    if let Some(b) = board.rank_if_valid(1, j) {
                        match a.cmp(&b) {
                            Ordering::Less => *net -= 1,
                            Ordering::Equal => expected.ties[i * width + j] += 1,
                            Ordering::Greater => *net += 1,
                        }
                    }
                }
            }
        }
        for track_ties in [false, true] {
            let mut grouped = Counts::<i8>::empty(width * width, track_ties);
            count_turn(&mut grouped, &rivers, &hands, width);
            assert_eq!(grouped.net[0], expected.net[0]);
            if track_ties {
                assert_eq!(grouped.ties, expected.ties);
            }
            grouped.finish(&hands[0], false);
            for (i, &a) in support.combos[0].iter().enumerate() {
                for (j, &b) in support.combos[1].iter().enumerate() {
                    let cell = i * width + j;
                    let net = if a.overlaps(b) {
                        0
                    } else {
                        expected.net[0][cell]
                    };
                    assert_eq!(grouped.net[0][cell], net);
                    if track_ties {
                        let ties = if a.overlaps(b) {
                            0
                        } else {
                            expected.ties[cell]
                        };
                        assert_eq!(grouped.ties[cell], ties);
                    }
                }
            }
        }
    }
}

impl<T: Copy + Into<f64>> Counts<T> {
    fn values(&self, p: usize, opponent: &[f64], price: &Price, out: &mut [f64], symmetric: bool) {
        if p == 1 && !symmetric && self.net[1].is_empty() {
            // Odd-pot asymmetrical ranges store one orientation to keep
            // exact tie counts within the memory bound. Walk each row once.
            for value in out.iter_mut() {
                *value *= price.baseline;
            }
            for ((net, ties), &w) in self.net[0]
                .chunks_exact(out.len())
                .zip(self.ties.chunks_exact(out.len()))
                .zip(opponent)
            {
                if w == 0.0 {
                    continue;
                }
                let net_scale = -w * price.net;
                let tie_scale = w * price.ties;
                for ((value, &net), &ties) in out.iter_mut().zip(net).zip(ties) {
                    *value += net.into() * net_scale + ties.into() * tie_scale;
                }
            }
            return;
        }
        let net = &self.net[if symmetric { 0 } else { p }];
        price_rows(
            net,
            (price.ties != 0.0).then_some(&self.ties),
            opponent,
            price,
            out,
        );
    }
}

#[inline]
fn price_rows<T: Copy + Into<f64>>(
    net: &[T],
    ties: Option<&[T]>,
    opponent: &[f64],
    price: &Price,
    out: &mut [f64],
) {
    let width = opponent.len();
    let (reach, tail) = opponent.as_chunks::<4>();
    let mut live = [0; COMPACT_WIDTH / 4];
    let mut len = 0;
    for (i, chunk) in reach.iter().enumerate() {
        if chunk.iter().any(|&w| w != 0.0) {
            live[len] = i;
            len += 1;
        }
    }
    let sparse = (len < reach.len() / 2).then_some(&live[..len]);
    for (i, (value, net)) in out.iter_mut().zip(net.chunks_exact(width)).enumerate() {
        if *value == 0.0 {
            continue;
        }
        let ties = ties.map_or(0.0, |ties| {
            dot(&ties[i * width..(i + 1) * width], reach, tail, sparse)
        });
        *value =
            *value * price.baseline + dot(net, reach, tail, sparse) * price.net + ties * price.ties;
    }
}

#[inline]
fn dot<T: Copy + Into<f64>>(
    counts: &[T],
    reach: &[[f64; 4]],
    tail: &[f64],
    sparse: Option<&[usize]>,
) -> f64 {
    let (counts, trailing) = counts.as_chunks::<4>();
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    let accum = dot_simd(counts, reach, sparse);
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    let accum = {
        let mut accum = [0.0; 4];
        if let Some(live) = sparse {
            for &j in live {
                for k in 0..4 {
                    accum[k] += counts[j][k].into() * reach[j][k];
                }
            }
        } else {
            for (counts, weights) in counts.iter().zip(reach) {
                for k in 0..4 {
                    accum[k] += counts[k].into() * weights[k];
                }
            }
        }
        accum
    };
    trailing
        .iter()
        .zip(tail)
        .fold(accum.into_iter().sum(), |sum, (&count, &w)| {
            sum + count.into() * w
        })
}

// Keep the four original reduction chains in the same order. Convert
// independent i8/i16 all-in counts four at a time, including sparse runs.
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline]
fn dot_simd<T: Copy + Into<f64>>(
    counts: &[[T; 4]],
    weights: &[[f64; 4]],
    sparse: Option<&[usize]>,
) -> [f64; 4] {
    use core::arch::wasm32::*;
    const { assert!(size_of::<T>() == 1 || size_of::<T>() == 2) };
    let mut low = f64x2_splat(0.0);
    let mut high = f64x2_splat(0.0);
    let mut add = |counts: &[T; 4], weights: &[f64; 4]| {
        // SAFETY: A chunk contains four signed counts and four f64 weights.
        // Both loads may be unaligned. Only i8 and i16 instantiate this helper.
        unsafe {
            let narrow = if size_of::<T>() == 1 {
                i16x8_extend_low_i8x16(v128_load32_zero(counts.as_ptr().cast()))
            } else {
                v128_load64_zero(counts.as_ptr().cast())
            };
            let lanes = i32x4_extend_low_i16x8(narrow);
            let a = f64x2_convert_low_i32x4(lanes);
            let b = f64x2_convert_low_i32x4(i64x2_shuffle::<1, 0>(lanes, lanes));
            low = f64x2_add(low, f64x2_mul(a, v128_load(weights.as_ptr().cast())));
            high = f64x2_add(
                high,
                f64x2_mul(b, v128_load(weights.as_ptr().add(2).cast())),
            );
        }
    };
    if let Some(live) = sparse {
        for &j in live {
            add(&counts[j], &weights[j]);
        }
    } else {
        for (c, w) in counts.iter().zip(weights) {
            add(c, w);
        }
    }
    [
        f64x2_extract_lane::<0>(low),
        f64x2_extract_lane::<1>(low),
        f64x2_extract_lane::<0>(high),
        f64x2_extract_lane::<1>(high),
    ]
}
