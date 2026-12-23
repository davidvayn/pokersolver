//! Four terminal reaches share the same rank prefixes and blocker indexes.
//! This is a training kernel. Frozen policy qualification still uses f64.
use super::super::{RiverBatch, MAX_BATCH_HANDS};
use super::{Hands, IndexPlan, Indexed, Plan, Row, Slot, Tie, MAX_HANDS, MAX_SLOTS};
use std::cell::{OnceCell, RefCell};

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
mod vector {
    pub(super) use core::arch::wasm32::{
        f32x4 as pack, f32x4_add as add, f32x4_le as le, f32x4_max as max, f32x4_mul as mul,
        f32x4_splat as splat, f32x4_sub as sub, v128 as Four,
    };
    use core::arch::wasm32::{f32x4_extract_lane, i32x4_bitmask};

    pub(super) const ZERO: Four = pack(0.0, 0.0, 0.0, 0.0);

    #[inline(always)]
    pub(super) fn unpack(v: Four) -> [f32; 4] {
        [
            f32x4_extract_lane::<0>(v),
            f32x4_extract_lane::<1>(v),
            f32x4_extract_lane::<2>(v),
            f32x4_extract_lane::<3>(v),
        ]
    }

    #[inline(always)]
    pub(super) fn bits(v: Four) -> u32 {
        i32x4_bitmask(v) as u32
    }
}

#[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
mod vector {
    pub(super) type Four = [f32; 4];
    pub(super) const ZERO: Four = [0.0; 4];

    #[inline(always)]
    pub(super) fn pack(a: f32, b: f32, c: f32, d: f32) -> Four {
        [a, b, c, d]
    }

    #[inline(always)]
    pub(super) fn unpack(v: Four) -> [f32; 4] {
        v
    }

    #[inline(always)]
    pub(super) fn splat(v: f32) -> Four {
        [v; 4]
    }

    #[inline(always)]
    pub(super) fn add(a: Four, b: Four) -> Four {
        std::array::from_fn(|i| a[i] + b[i])
    }

    #[inline(always)]
    pub(super) fn sub(a: Four, b: Four) -> Four {
        std::array::from_fn(|i| a[i] - b[i])
    }

    #[inline(always)]
    pub(super) fn mul(a: Four, b: Four) -> Four {
        std::array::from_fn(|i| a[i] * b[i])
    }

    #[inline(always)]
    pub(super) fn max(a: Four, b: Four) -> Four {
        std::array::from_fn(|i| if a[i] > b[i] { a[i] } else { b[i] })
    }

    #[inline(always)]
    pub(super) fn le(a: Four, b: Four) -> Four {
        std::array::from_fn(|i| if a[i] <= b[i] { -1.0 } else { 0.0 })
    }

    #[inline(always)]
    pub(super) fn bits(v: Four) -> u32 {
        v.into_iter()
            .enumerate()
            .map(|(i, x)| u32::from(x.is_sign_negative()) << i)
            .sum()
    }
}

use vector::{add, bits, le, max, mul, pack, splat, sub, unpack, Four, ZERO};

struct BatchScratch {
    slots: [Four; MAX_SLOTS],
    prefix: [Four; MAX_HANDS + 1],
}

pub(in crate::river) fn batch_scratch_bytes(workers: usize) -> u64 {
    (workers.max(1) * size_of::<BatchScratch>()) as u64
}

thread_local! {
    static SCRATCH: RefCell<BatchScratch> = const {
        RefCell::new(BatchScratch {
            slots: [ZERO; MAX_SLOTS],
            prefix: [ZERO; MAX_HANDS + 1],
        })
    };
}

struct Showdown {
    total: Four,
    small: Four,
    active: u32,
    fold_live: [bool; 2],
    showdown_support: [OnceCell<LiveCombos>; 4],
    fold_support: [OnceCell<LiveCombos>; 2],
    loss: Four,
    win: Four,
    tie: Four,
}

impl Indexed {
    pub(in crate::river) fn batch(&self, hands: &Hands, mut batch: RiverBatch<'_>) {
        let width = hands.combos[1 - batch.player].len();
        debug_assert!(hands.supports_batched_river(batch.player, MAX_BATCH_HANDS));
        debug_assert!(batch
            .reaches
            .iter()
            .chain(&batch.fold_reaches)
            .all(|reach| reach.len() == width
                && reach
                    .iter()
                    .zip(&hands.valid[1 - batch.player])
                    .all(|(&w, &valid)| valid || w == 0.0)));
        for slice in batch.values.iter_mut().chain(&mut batch.response_mass) {
            slice.fill(0.0);
        }
        SCRATCH.with_borrow_mut(|scratch| {
            let [a, b, c, d] = batch.reaches;
            let mut total = ZERO;
            for (j, cell) in scratch.slots[1..=width].iter_mut().enumerate() {
                // The chance parent has already masked all four reaches.
                let next = pack(a[j] as f32, b[j] as f32, c[j] as f32, d[j] as f32);
                *cell = next;
                total = add(total, next);
            }
            let mut active = 0b1111;
            for (lane, sum) in unpack(total).into_iter().enumerate() {
                if sum == 0.0 && batch.reaches[lane].iter().all(|&w| w == 0.0) {
                    active &= !(1 << lane);
                }
            }
            let loss = batch.showdown.map(|pay| pay[0] as f32);
            let win = batch.showdown.map(|pay| (pay[2] - pay[0]) as f32);
            let tie = batch.showdown.map(|pay| (pay[1] - pay[0]) as f32);
            let pack = |[a, b, c, d]: [f32; 4]| pack(a, b, c, d);
            let inputs = Showdown {
                total,
                small: mul(total, splat(1e-4)),
                active,
                fold_live: batch
                    .fold_reaches
                    .map(|reach| reach.iter().any(|&w| w != 0.0)),
                showdown_support: std::array::from_fn(|_| OnceCell::new()),
                fold_support: std::array::from_fn(|_| OnceCell::new()),
                loss: pack(loss),
                win: pack(win),
                tie: pack(tie),
            };
            match &self.plan {
                IndexPlan::Compact(plan) => plan.batch(hands, &mut batch, &inputs, scratch),
                IndexPlan::Wide(plan) => plan.batch(hands, &mut batch, &inputs, scratch),
            }
        });
    }
}

impl<I: Slot> Plan<I> {
    fn batch(
        &self,
        hands: &Hands,
        args: &mut RiverBatch<'_>,
        inputs: &Showdown,
        scratch: &mut BatchScratch,
    ) {
        let q = 1 - args.player;
        Self::add_sums(
            &mut scratch.slots,
            hands.combos[q].len() + 1,
            &self.sums,
            |a, b| add(a, b),
        );
        let mut prefix = ZERO;
        for (cell, hand) in scratch.prefix[1..].iter_mut().zip(&hands.sorted[q]) {
            prefix = add(prefix, scratch.slots[hand.id() + 1]);
            *cell = prefix;
        }

        let (without_ties, tied) = self.rows.split_at(self.rows.len() - self.ties.len());
        if args.root_is_ours {
            Self::batch_rows::<false, true>(without_ties, &[], hands, args, inputs, scratch);
            Self::batch_rows::<true, true>(tied, &self.ties, hands, args, inputs, scratch);
        } else {
            Self::batch_rows::<false, false>(without_ties, &[], hands, args, inputs, scratch);
            Self::batch_rows::<true, false>(tied, &self.ties, hands, args, inputs, scratch);
        }
    }

    fn batch_rows<const TIES: bool, const PARTITIONED: bool>(
        rows: &[Row<I>],
        ties: &[Tie<I>],
        hands: &Hands,
        args: &mut RiverBatch<'_>,
        inputs: &Showdown,
        scratch: &BatchScratch,
    ) {
        let slots = &scratch.slots;
        let [first_response, second_response, first_wager, second_wager] = &mut args.values;
        let [first_mass, second_mass] = &mut args.response_mass;
        for (j, row) in rows.iter().enumerate() {
            let i = row.own as usize;
            let same = row.same.read(slots);
            let mass = remove(inputs.total, row.all, same, slots);
            let prefix = scratch.prefix[row.start.into()];
            let lower = remove(prefix, row.lower, ZERO, slots);
            let value = add(mul(mass, inputs.loss), mul(lower, inputs.win));
            let value = if TIES {
                let tie = &ties[j];
                let tied = remove(tie.total.read(slots), tie.cards, same, slots);
                add(value, mul(tied, inputs.tie))
            } else {
                value
            };
            let mut masses = unpack(mass).map(f64::from);
            let mut values = unpack(value).map(f64::from);
            let rare = bits(le(mass, inputs.small)) & inputs.active;
            if rare != 0 {
                correct_showdowns(
                    hands,
                    args.player,
                    args.reaches,
                    args.showdown,
                    &inputs.showdown_support,
                    i,
                    rare,
                    &mut masses,
                    &mut values,
                );
            }
            let total = if PARTITIONED {
                (args.check_mass[i] + masses[0]) + masses[1]
            } else {
                args.check_mass[i]
            };
            first_mass[i] = masses[0];
            second_mass[i] = masses[1];
            first_response[i] = values[0];
            second_response[i] = values[1];
            let first = wager_fold_mass(
                hands,
                args.player,
                i,
                total,
                masses[2],
                args.fold_reaches[0],
                inputs.fold_live[0],
                &inputs.fold_support[0],
            );
            let second = wager_fold_mass(
                hands,
                args.player,
                i,
                total,
                masses[3],
                args.fold_reaches[1],
                inputs.fold_live[1],
                &inputs.fold_support[1],
            );
            first_wager[i] = first * args.fold_pay[0] + values[2];
            second_wager[i] = second * args.fold_pay[1] + values[3];
        }
    }
}

#[inline(always)]
fn remove<I: Slot>(total: Four, [a, b]: [I; 2], same: Four, slots: &[Four; MAX_SLOTS]) -> Four {
    max(
        add(sub(sub(total, a.read(slots)), b.read(slots)), same),
        ZERO,
    )
}

// Lazy, in canonical range order. A sparse all-in range costs only one
// lookup per live opponent after the first near-cancellation in that lane.
const WORDS: usize = MAX_BATCH_HANDS.div_ceil(64);
struct LiveCombos([u64; WORDS]);

impl LiveCombos {
    fn collect(reach: &[f64]) -> Self {
        debug_assert!(reach.len() <= MAX_BATCH_HANDS);
        let mut words = [0; WORDS];
        for (word, weights) in words.iter_mut().zip(reach.chunks(64)) {
            for (j, &w) in weights.iter().enumerate() {
                *word |= u64::from(w != 0.0) << j;
            }
        }
        Self(words)
    }

    #[inline]
    fn each_compatible(
        &self,
        hands: &Hands,
        p: usize,
        hand: usize,
        mut consume: impl FnMut(usize),
    ) {
        let blocker = hands.board_mask | hands.masks[p][hand];
        let masks = &hands.masks[1 - p];
        for (word, mut live) in self.0[..masks.len().div_ceil(64)]
            .iter()
            .copied()
            .enumerate()
        {
            let start = word * 64;
            while live != 0 {
                let j = start + live.trailing_zeros() as usize;
                if masks[j] & blocker == 0 {
                    consume(j);
                }
                live &= live - 1;
            }
        }
    }
}

#[cold]
fn correct_showdowns(
    hands: &Hands,
    player: usize,
    reaches: [&[f64]; 4],
    showdown: [[f64; 3]; 4],
    support: &[OnceCell<LiveCombos>; 4],
    hand: usize,
    rare: u32,
    masses: &mut [f64; 4],
    values: &mut [f64; 4],
) {
    let mut rare = rare;
    let rank = hands.ranks[player][hand];
    let opposing_ranks = &hands.ranks[1 - player];
    while rare != 0 {
        let lane = rare.trailing_zeros() as usize;
        let reach = reaches[lane];
        let payoff = showdown[lane];
        let live = support[lane].get_or_init(|| LiveCombos::collect(reach));
        let (mut mass, mut value) = (0.0, 0.0);
        live.each_compatible(hands, player, hand, |j| {
            let other = opposing_ranks[j];
            let outcome = usize::from(rank >= other) + usize::from(rank > other);
            mass += reach[j];
            value += reach[j] * payoff[outcome];
        });
        masses[lane] = mass;
        values[lane] = value;
        rare &= rare - 1;
    }
}

#[inline(always)]
fn wager_fold_mass(
    hands: &Hands,
    player: usize,
    hand: usize,
    total: f64,
    call: f64,
    fold: &[f64],
    live: bool,
    support: &OnceCell<LiveCombos>,
) -> f64 {
    if !live {
        return 0.0;
    }
    let mass = total - call;
    // Compatible fold is the difference of two rounded aggregates. Retain
    // small true masses with a direct sum if that subtraction can lose
    // precision, including when the rounding made it negative.
    if mass <= total * 1e-4 && (total != 0.0 || call != 0.0) {
        direct_fold_mass(hands, player, hand, fold, support)
    } else {
        mass
    }
}

#[cold]
fn direct_fold_mass(
    hands: &Hands,
    player: usize,
    hand: usize,
    fold: &[f64],
    support: &OnceCell<LiveCombos>,
) -> f64 {
    let mut mass = 0.0;
    support
        .get_or_init(|| LiveCombos::collect(fold))
        .each_compatible(hands, player, hand, |j| mass += fold[j]);
    mass
}
#[cfg(test)]
mod tests {
    use super::*;
    use crate::river::{kernel::bench, TrainingSchedule};

    #[test]
    fn four_terminal_lanes_match_direct_pair_values_and_compatible_masses() {
        assert_four_terminal_lanes(128, 97);
        assert_four_terminal_lanes(256, 255);
    }

    fn assert_four_terminal_lanes(first_width: usize, second_width: usize) {
        let mut support = bench::support(first_width, second_width);
        std::sync::Arc::get_mut(&mut support).unwrap().batched = true;
        let hands = Hands::new(support, &[48, 37, 22, 3, 15]);
        let showdown = [
            [-4.0, 1.5, 7.0],
            [-7.0, 2.0, 11.0],
            [-5.0, 1.0, 7.0],
            [-33.0, 4.0, 41.0],
        ];
        let fold_pay = [4.0, 6.0];
        let legacy_limit = TrainingSchedule::WideFlopBatched.batch_hand_limit();
        let extended_limit = TrainingSchedule::WideFlopBatchedExtended.batch_hand_limit();
        for p in 0..2 {
            let q = 1 - p;
            let width = hands.combos[p].len();
            let other = hands.combos[q].len();
            assert!(hands.supports_batched_river(p, extended_limit));
            assert_eq!(
                hands.supports_batched_river(p, legacy_limit),
                width.max(other) <= legacy_limit,
            );
            assert!(hands.valid[p].iter().any(|&v| !v));
            let legal = |i: usize, j: usize| {
                hands.valid[p][i]
                    && hands.valid[q][j]
                    && !hands.combos[p][i].overlaps(hands.combos[q][j])
            };
            let (tied_own, tied_opponent) = (0..width)
                .find_map(|i| {
                    (0..other)
                        .find(|&j| legal(i, j) && hands.ranks[p][i] == hands.ranks[q][j])
                        .map(|j| (i, j))
                })
                .expect("fixture includes a compatible tie");
            let (blocked_own, blocker, tiny_live) = (0..width)
                .filter(|&i| hands.valid[p][i])
                .find_map(|i| {
                    let b = (0..other).find(|&j| hands.valid[q][j] && !legal(i, j))?;
                    let t = (0..other).rev().find(|&j| legal(i, j))?;
                    Some((i, b, t))
                })
                .expect("fixture includes a private blocker and compatible alternative");
            if other > 192 {
                assert!(
                    tiny_live >= 192,
                    "the wide fallback must visit its final mask word"
                );
            }
            let direct = |i, reach: &[f64], pay: [f64; 3]| {
                reach.iter().enumerate().filter(|&(j, _)| legal(i, j)).fold(
                    (0.0, 0.0),
                    |(mass, value), (j, &w)| {
                        let our = hands.ranks[p][i];
                        let their = hands.ranks[q][j];
                        let outcome = usize::from(our >= their) + usize::from(our > their);
                        (mass + w, value + w * pay[outcome])
                    },
                )
            };

            for root_is_ours in [false, true] {
                for sparse in [false, true] {
                    let check: Vec<f64> = (0..other)
                        .map(|j| {
                            if hands.valid[q][j] {
                                (1 + (13 * j) % 19) as f64 / 4096.0
                            } else {
                                0.0
                            }
                        })
                        .collect();
                    let mut first = check.iter().map(|w| w * 0.31).collect::<Vec<_>>();
                    let mut second = check.iter().map(|w| w * 0.53).collect::<Vec<_>>();
                    if sparse {
                        first.fill(0.0);
                        first[blocker] = if root_is_ours { 0.125 } else { 1e-58 };
                        // The packed f32 lane cannot represent this weight.
                        first[tiny_live] = 1e-60;
                        second.fill(0.0);
                        second[tied_opponent] = 0.0625;
                    }
                    let parent: Vec<_> = (0..other)
                        .map(|j| {
                            if root_is_ours {
                                check[j] + first[j] + second[j]
                            } else {
                                check[j]
                            }
                        })
                        .collect();
                    let folds = [
                        // Exercise the direct fold fallback after cancellation.
                        parent.iter().map(|w| w * 1e-8).collect::<Vec<_>>(),
                        parent
                            .iter()
                            .enumerate()
                            .map(|(j, w)| w * ((7 * j) % 17) as f64 / 17.0)
                            .collect(),
                    ];
                    let calls: [Vec<f64>; 2] = folds.each_ref().map(|reach| {
                        parent
                            .iter()
                            .zip(reach)
                            .map(|(total, fold)| total - fold)
                            .collect()
                    });
                    let check_mass: Vec<_> =
                        (0..width).map(|i| direct(i, &check, [0.0; 3]).0).collect();
                    let reaches = [&first[..], &second, &calls[0], &calls[1]];
                    let mut values: [Vec<f64>; 4] = std::array::from_fn(|_| vec![f64::NAN; width]);
                    let mut masses: [Vec<f64>; 2] = std::array::from_fn(|_| vec![f64::NAN; width]);
                    hands.batched_river_into(RiverBatch {
                        player: p,
                        reaches,
                        fold_reaches: [&folds[0], &folds[1]],
                        showdown,
                        fold_pay,
                        check_mass: &check_mass,
                        root_is_ours,
                        values: values.each_mut().map(Vec::as_mut_slice),
                        response_mass: masses.each_mut().map(Vec::as_mut_slice),
                    });
                    for lane in 0..4 {
                        let mass_scale = reaches[lane].iter().sum::<f64>();
                        let payoff_scale =
                            showdown[lane].iter().map(|v| v.abs()).fold(0.0, f64::max);
                        let value_scale = if lane < 2 {
                            mass_scale * payoff_scale
                        } else {
                            mass_scale * payoff_scale
                                + folds[lane - 2].iter().sum::<f64>() * fold_pay[lane - 2]
                        };
                        for i in 0..width {
                            let (mass, call) = direct(i, reaches[lane], showdown[lane]);
                            let expected = if lane < 2 {
                                assert!((masses[lane][i] - mass).abs() <= 2e-5 * mass_scale);
                                call
                            } else {
                                call + fold_pay[lane - 2] * direct(i, &folds[lane - 2], [0.0; 3]).0
                            };
                            assert!(
                                (values[lane][i] - expected).abs() <= 2e-5 * value_scale,
                                "seat={p} root_is_ours={root_is_ours} sparse={sparse} lane={lane} hand={i}: {} vs {expected}",
                                values[lane][i],
                            );
                            if !hands.valid[p][i] {
                                assert_eq!(values[lane][i], 0.0);
                            }
                        }
                    }
                    let close_parent = direct(blocked_own, &parent, [0.0; 3]).0;
                    assert_eq!(
                        wager_fold_mass(
                            &hands,
                            p,
                            blocked_own,
                            close_parent,
                            close_parent,
                            &folds[0],
                            true,
                            &OnceCell::new(),
                        ),
                        direct(blocked_own, &folds[0], [0.0; 3]).0,
                    );
                    if sparse {
                        assert_eq!(masses[0][blocked_own], 1e-60);
                        assert_eq!(
                            values[0][blocked_own],
                            direct(blocked_own, reaches[0], showdown[0]).1,
                        );
                        assert_eq!(masses[1][tied_own], 0.0625);
                        assert_eq!(values[1][tied_own], 0.0625 * showdown[1][1]);
                    }
                }
            }
        }
    }
}
