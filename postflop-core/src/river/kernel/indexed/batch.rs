//! Four f32 terminal reaches and the f64 check share one rank and blocker pass.
//! This is a training kernel. Frozen policy qualification still uses f64.
use super::super::{RiverBatch, MAX_FULL_BATCH_HANDS};
use super::{
    Buffers, FullScratch, Hands, IndexPlan, Indexed, LegacyScratch, Plan, Row, Slot, Sum, Tie,
    FULL_WORDS, MAX_HANDS,
};
use std::cell::{OnceCell, RefCell};

mod streamed;

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
mod vector {
    pub(super) use core::arch::wasm32::{
        f32x4 as pack, f32x4_add as add, f32x4_le as le, f32x4_max as max, f32x4_mul as mul,
        f32x4_splat as splat, f32x4_sub as sub, v128 as Four,
    };
    use core::arch::wasm32::{
        f32x4_demote_f64x2_zero, f32x4_extract_lane, i32x4_bitmask, i32x4_shuffle, i64x2_shuffle,
        v128_load,
    };

    pub(super) const ZERO: Four = pack(0.0, 0.0, 0.0, 0.0);

    #[inline(always)]
    pub(super) fn load_pair(values: &[f64; 2]) -> Four {
        // SAFETY: Both f64s are readable and WASM supports unaligned loads.
        unsafe { v128_load(values.as_ptr().cast()) }
    }

    #[inline(always)]
    pub(super) fn pack_reach_pair(reaches: [Four; 4]) -> [Four; 2] {
        let [a, b, c, d] = reaches.map(|v| f32x4_demote_f64x2_zero(v));
        let ab = i32x4_shuffle::<0, 4, 1, 5>(a, b);
        let cd = i32x4_shuffle::<0, 4, 1, 5>(c, d);
        [i64x2_shuffle::<0, 2>(ab, cd), i64x2_shuffle::<1, 3>(ab, cd)]
    }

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

const WORDS: usize = MAX_HANDS.div_ceil(64);

pub(in crate::river) fn batch_scratch_bytes(workers: usize) -> u64 {
    (workers.max(1) * size_of::<LegacyScratch<Four>>()) as u64
}

thread_local! {
    static SCRATCH: RefCell<LegacyScratch<Four>> = const { RefCell::new(LegacyScratch::new(ZERO)) };
    static FULL_SCRATCH: RefCell<FullScratch<Four>> = RefCell::new(FullScratch::new(ZERO));
}

struct Showdown<const W: usize> {
    total: Four,
    small: Four,
    active: u32,
    fold_live: [bool; 2],
    showdown_support: [OnceCell<LiveCombos<W>>; 4],
    fold_support: [OnceCell<LiveCombos<W>>; 2],
    loss: Four,
    win: Four,
    tie: Four,
}

#[derive(Clone, Copy)]
struct Check {
    total: f64,
    small: f64,
    loss: f64,
    win: f64,
    tie: f64,
}

impl Indexed {
    pub(in crate::river) fn batch(&self, hands: &Hands, mut batch: RiverBatch<'_>) {
        let width = hands.combos[1 - batch.player].len();
        debug_assert!(hands.supports_batched_river(batch.player, MAX_FULL_BATCH_HANDS));
        debug_assert!(batch
            .reaches
            .iter()
            .chain(&batch.fold_reaches)
            .chain([&batch.check_reach])
            .all(|reach| reach.len() == width
                && reach
                    .iter()
                    .zip(&hands.valid[1 - batch.player])
                    .all(|(&w, &valid)| valid || w == 0.0)));
        let [first_call, second_call, first_wager, second_wager] = &mut batch.values;
        let [first_mass, second_mass] = &mut batch.response_mass;
        clear_blocked(
            hands,
            1 - batch.player,
            [
                first_call,
                second_call,
                first_wager,
                second_wager,
                first_mass,
                second_mass,
            ],
        );
        let check = batch.check_reach;
        // The chance parent already zeroed board-blocked hands. The f64
        // direct-value and mass thresholds therefore use the same total.
        let check_total = check.iter().sum::<f64>();
        let [loss, tied, win] = batch.check_showdown;
        // Preserve the existing singleton and zero-payoff arithmetic before
        // borrowing the indexed scratch that those paths can use themselves.
        let check = if batch.check_showdown == [0.0; 3]
            || check
                .iter()
                .position(|w| w.to_bits() != 0)
                .is_some_and(|first| {
                    hands.is_single_showdown(batch.player, check, batch.check_showdown, first)
                }) {
            hands.check_mass_into(
                batch.player,
                check,
                batch.check_showdown,
                batch.check_value,
                batch.check_mass,
            );
            None
        } else if check_total != 0.0 {
            clear_blocked(
                hands,
                1 - batch.player,
                [&mut *batch.check_value, &mut *batch.check_mass],
            );
            Some(Check {
                total: check_total,
                small: check_total * 1e-4,
                loss,
                win: win - loss,
                tie: tied - loss,
            })
        } else {
            batch.check_value.fill(0.0);
            batch.check_mass.fill(0.0);
            None
        };
        if let IndexPlan::Full(full) = &self.plan {
            FULL_SCRATCH.with_borrow_mut(|scratch| {
                super::FULL_SCRATCH.with_borrow_mut(|exact| {
                    full.plan.batch::<_, _, FULL_WORDS>(
                        hands,
                        &mut batch,
                        scratch.buffers(),
                        check,
                        exact.buffers(),
                    );
                });
            });
        } else {
            SCRATCH.with_borrow_mut(|scratch| {
                super::SCRATCH.with_borrow_mut(|exact| match &self.plan {
                    IndexPlan::Compact(plan) => plan.batch::<_, _, WORDS>(
                        hands,
                        &mut batch,
                        scratch.buffers(),
                        check,
                        exact.buffers(),
                    ),
                    IndexPlan::Wide(plan) => plan.batch::<_, _, WORDS>(
                        hands,
                        &mut batch,
                        scratch.buffers(),
                        check,
                        exact.buffers(),
                    ),
                    IndexPlan::Full(_) => unreachable!(),
                });
            });
        }
        if check.is_some() && batch.check_mass.iter().all(|&m| m == 0.0) {
            batch.check_value.fill(0.0);
        }
    }
}

fn clear_blocked<const N: usize>(hands: &Hands, opposing: usize, mut outputs: [&mut [f64]; N]) {
    let width = hands.combos[1 - opposing].len();
    if let Some(index) = hands.indexed[opposing]
        .as_ref()
        .filter(|_| outputs.iter().all(|output| output.len() == width))
    {
        // The opposite direction records our board-blocked rows. Both
        // sweeps overwrite all other rows, including inactive wager lanes.
        for (word, &blocked) in index.blocked().iter().take(width.div_ceil(64)).enumerate() {
            let mut blocked = blocked;
            while blocked != 0 {
                let i = 64 * word + blocked.trailing_zeros() as usize;
                for out in &mut outputs {
                    out[i] = 0.0;
                }
                blocked &= blocked - 1;
            }
        }
    } else {
        for out in outputs {
            out.fill(0.0);
        }
    }
}

fn pack_reaches([a, b, c, d]: [&[f64]; 4], slots: &mut [Four]) -> Four {
    let mut total = ZERO;
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    let done = {
        let pairs = slots.as_chunks_mut::<2>().0;
        let count = pairs.len();
        for ((((cells, a), b), c), d) in pairs
            .iter_mut()
            .zip(a.as_chunks::<2>().0)
            .zip(b.as_chunks::<2>().0)
            .zip(c.as_chunks::<2>().0)
            .zip(d.as_chunks::<2>().0)
        {
            *cells = vector::pack_reach_pair([a, b, c, d].map(vector::load_pair));
            // Keep each lane's original canonical sum order.
            total = add(total, cells[0]);
            total = add(total, cells[1]);
        }
        count * 2
    };
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    let done = 0;
    for ((((cell, &a), &b), &c), &d) in slots[done..]
        .iter_mut()
        .zip(&a[done..])
        .zip(&b[done..])
        .zip(&c[done..])
        .zip(&d[done..])
    {
        let next = pack(a as f32, b as f32, c as f32, d as f32);
        *cell = next;
        total = add(total, next);
    }
    total
}

impl<I: Slot, H: Slot> Plan<I, H> {
    fn batch<const S: usize, const P: usize, const W: usize>(
        &self,
        hands: &Hands,
        args: &mut RiverBatch<'_>,
        scratch: Buffers<'_, Four, S, P>,
        check: Option<Check>,
        exact: Buffers<'_, f64, S, P>,
    ) {
        let q = 1 - args.player;
        let width = hands.combos[q].len();
        let start = width + 1;
        // The chance parent has already masked all five reaches.
        let total = pack_reaches(
            args.reaches.map(|r| &r[..width]),
            &mut scratch.slots[1..start],
        );
        let mut active = 0b1111;
        for (lane, sum) in unpack(total).into_iter().enumerate() {
            if sum == 0.0 && args.reaches[lane].iter().all(|&w| w == 0.0) {
                active &= !(1 << lane);
            }
        }
        let loss = args.showdown.map(|pay| pay[0] as f32);
        let win = args.showdown.map(|pay| (pay[2] - pay[0]) as f32);
        let tie = args.showdown.map(|pay| (pay[1] - pay[0]) as f32);
        let pack = |[a, b, c, d]: [f32; 4]| pack(a, b, c, d);
        let inputs = Showdown::<W> {
            total,
            small: mul(total, splat(1e-4)),
            active,
            fold_live: args
                .fold_reaches
                .map(|reach| reach.iter().any(|&w| w != 0.0)),
            showdown_support: std::array::from_fn(|_| OnceCell::new()),
            fold_support: std::array::from_fn(|_| OnceCell::new()),
            loss: pack(loss),
            win: pack(win),
            tie: pack(tie),
        };
        if check.is_some() {
            // Preserve the canonical order of the two independent sums.
            // Sharing the indices requires no new per-board or lane storage.
            exact.slots[1..start].copy_from_slice(args.check_reach);
            assert!(start + self.sums.len() <= S);
            for (k, sum) in self.sums.iter().enumerate() {
                let Sum { left, right } = *sum;
                let right = right.into() + 1;
                exact.slots[start + k] = left.read(exact.slots) + exact.slots[right];
                scratch.slots[start + k] = add(left.read(scratch.slots), scratch.slots[right]);
            }
            let mut prefix = ZERO;
            let mut check_prefix = 0.0;
            for ((cell, check_cell), hand) in scratch.prefix[1..]
                .iter_mut()
                .zip(&mut exact.prefix[1..])
                .zip(&hands.sorted[q])
            {
                let j = hand.id() + 1;
                prefix = add(prefix, scratch.slots[j]);
                check_prefix += exact.slots[j];
                *cell = prefix;
                *check_cell = check_prefix;
            }
        } else {
            Self::add_sums(scratch.slots, start, &self.sums, |a, b| add(a, b));
            let mut prefix = ZERO;
            for (cell, hand) in scratch.prefix[1..].iter_mut().zip(&hands.sorted[q]) {
                prefix = add(prefix, scratch.slots[hand.id() + 1]);
                *cell = prefix;
            }
        }

        let (without_ties, tied) = self.rows.split_at(self.rows.len() - self.ties.len());
        let with_ties = tied.iter().zip(self.ties.iter().map(Some));
        let without_ties = without_ties.iter().map(|row| (row, None));
        if args.root_is_ours {
            Self::batch_rows::<true, S, P, W>(
                without_ties,
                hands,
                args,
                &inputs,
                &scratch,
                check,
                &exact,
            );
            Self::batch_rows::<true, S, P, W>(
                with_ties, hands, args, &inputs, &scratch, check, &exact,
            );
        } else {
            Self::batch_rows::<false, S, P, W>(
                without_ties,
                hands,
                args,
                &inputs,
                &scratch,
                check,
                &exact,
            );
            Self::batch_rows::<false, S, P, W>(
                with_ties, hands, args, &inputs, &scratch, check, &exact,
            );
        }
    }

    #[inline(always)]
    fn batch_rows<'a, const PARTITIONED: bool, const S: usize, const P: usize, const W: usize>(
        rows: impl Iterator<Item = (&'a Row<I, H>, Option<&'a Tie<I>>)>,
        hands: &Hands,
        args: &mut RiverBatch<'_>,
        inputs: &Showdown<W>,
        scratch: &Buffers<'_, Four, S, P>,
        check: Option<Check>,
        exact: &Buffers<'_, f64, S, P>,
    ) where
        I: 'a,
        H: 'a,
    {
        let slots = &*scratch.slots;
        let [first_response, second_response, first_wager, second_wager] = &mut args.values;
        let [first_mass, second_mass] = &mut args.response_mass;
        // A single common width lets the compiler share the bounds check
        // across all eight stores, including the two tied-row specializations.
        let width = first_mass.len();
        assert_eq!(width, second_mass.len());
        assert_eq!(width, first_response.len());
        assert_eq!(width, second_response.len());
        assert_eq!(width, first_wager.len());
        assert_eq!(width, second_wager.len());
        assert_eq!(width, args.check_mass.len());
        assert_eq!(width, args.check_value.len());
        for (row, tie) in rows {
            let i = row.own.into();
            assert!(i < width);
            let same = row.same.read(slots);
            let mass = remove(inputs.total, row.all, same, slots);
            let prefix = scratch.prefix[row.start.into()];
            let lower = remove(prefix, row.lower, ZERO, slots);
            let value = add(mul(mass, inputs.loss), mul(lower, inputs.win));
            let value = if let Some(tie) = tie {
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
            let check_mass = if let Some(check) = check {
                let (mass, value) = check.row(
                    hands,
                    args.player,
                    args.check_reach,
                    args.check_showdown,
                    row,
                    tie,
                    exact,
                );
                args.check_value[i] = value;
                args.check_mass[i] = mass;
                mass
            } else {
                args.check_mass[i]
            };
            let total = if PARTITIONED {
                (check_mass + masses[0]) + masses[1]
            } else {
                check_mass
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

impl Check {
    #[inline(always)]
    fn row<I: Slot, H: Slot, const S: usize, const P: usize>(
        self,
        hands: &Hands,
        player: usize,
        reach: &[f64],
        pay: [f64; 3],
        row: &Row<I, H>,
        tie: Option<&Tie<I>>,
        exact: &Buffers<'_, f64, S, P>,
    ) -> (f64, f64) {
        let i = row.own.into();
        let slots = &*exact.slots;
        let remove = |mass: f64, [a, b]: [I; 2], same: f64| {
            (mass - a.read(slots) - b.read(slots) + same).max(0.0)
        };
        let same = row.same.read(slots);
        let mut mass = remove(self.total, row.all, same);
        if mass <= self.small {
            mass = hands.direct_mass(player, i, reach);
            if mass > 0.0 && mass <= self.small {
                return (mass, hands.direct_value(player, i, reach, pay));
            }
        }
        let lower = remove(exact.prefix[row.start.into()], row.lower, 0.0);
        let tied_value = match tie {
            Some(tie) => remove(tie.total.read(slots), tie.cards, same) * self.tie,
            None => 0.0 * self.tie,
        };
        (mass, mass * self.loss + lower * self.win + tied_value)
    }
}

#[inline(always)]
fn remove<I: Slot, const S: usize>(
    total: Four,
    [a, b]: [I; 2],
    same: Four,
    slots: &[Four; S],
) -> Four {
    max(
        add(sub(sub(total, a.read(slots)), b.read(slots)), same),
        ZERO,
    )
}

// Lazy, in canonical range order. A sparse all-in range costs only one
// lookup per live opponent after the first near-cancellation in that lane.
struct LiveCombos<const W: usize>([u64; W]);

impl<const W: usize> LiveCombos<W> {
    fn collect(reach: &[f64]) -> Self {
        debug_assert!(reach.len() <= 64 * W);
        let mut words = [0; W];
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
fn correct_showdowns<const W: usize>(
    hands: &Hands,
    player: usize,
    reaches: [&[f64]; 4],
    showdown: [[f64; 3]; 4],
    support: &[OnceCell<LiveCombos<W>>; 4],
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
fn wager_fold_mass<const W: usize>(
    hands: &Hands,
    player: usize,
    hand: usize,
    total: f64,
    call: f64,
    fold: &[f64],
    live: bool,
    support: &OnceCell<LiveCombos<W>>,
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
fn direct_fold_mass<const W: usize>(
    hands: &Hands,
    player: usize,
    hand: usize,
    fold: &[f64],
    support: &OnceCell<LiveCombos<W>>,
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
    fn five_terminal_reaches_match_values_and_compatible_masses() {
        assert_five_terminal_reaches(64, 64, false);
        assert_five_terminal_reaches(65, 127, false);
        assert_five_terminal_reaches(128, 97, false);
        assert_five_terminal_reaches(256, 255, false);
    }

    #[test]
    fn wide_terminal_reaches_match_values_and_compatible_masses() {
        assert_five_terminal_reaches(768, 512, false);
        assert_five_terminal_reaches(MAX_FULL_BATCH_HANDS, MAX_FULL_BATCH_HANDS, false);
    }

    #[test]
    fn streamed_terminal_reaches_match_values_and_compatible_masses() {
        assert_five_terminal_reaches(768, 512, true);
        assert_five_terminal_reaches(MAX_FULL_BATCH_HANDS, MAX_FULL_BATCH_HANDS, true);
    }

    fn assert_five_terminal_reaches(first_width: usize, second_width: usize, streamed: bool) {
        let mut support = bench::support(first_width, second_width);
        let options = std::sync::Arc::get_mut(&mut support).unwrap();
        let full = first_width.max(second_width) > MAX_HANDS;
        options.batched = true;
        options.full_index = full;
        let hands = Hands::new(support, &[48, 37, 22, 3, 15]);
        let showdown = [
            [-4.0, 1.5, 7.0],
            [-7.0, 2.0, 11.0],
            [-5.0, 1.0, 7.0],
            [-33.0, 4.0, 41.0],
        ];
        let fold_pay = [4.0, 6.0];
        let legacy_limit = TrainingSchedule::WideFlopBatched.batch_hand_limit();
        let extended_limit = if full {
            MAX_FULL_BATCH_HANDS
        } else {
            TrainingSchedule::WideFlopBatchedExtended.batch_hand_limit()
        };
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
                    tiny_live / 64 == (other - 1) / 64,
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
                // Regular and sparse wager lanes, then special check reaches.
                for case in 0..6 {
                    let sparse = case == 1;
                    let mut check: Vec<f64> = (0..other)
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
                    match case {
                        2 => check.fill(0.0),
                        3 => {
                            check.fill(0.0);
                            check[tied_opponent] = 0.03125;
                        }
                        4 => {
                            check.fill(0.0);
                            check[blocker] = 0.125;
                            check[tiny_live] = 1e-60;
                        }
                        _ => {}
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
                    let (mut check_value, mut check_mass) =
                        (vec![f64::NAN; width], vec![f64::NAN; width]);
                    let mut reference_value = check_value.clone();
                    let mut reference_mass = check_mass.clone();
                    let check_showdown = if case == 5 {
                        [0.0; 3]
                    } else {
                        [-1.0, 0.0, 2.0]
                    };
                    hands.check_mass_into(
                        p,
                        &check,
                        check_showdown,
                        &mut reference_value,
                        &mut reference_mass,
                    );
                    let reaches = [&first[..], &second, &calls[0], &calls[1]];
                    let mut values: [Vec<f64>; 4] = std::array::from_fn(|_| vec![f64::NAN; width]);
                    let mut masses: [Vec<f64>; 2] = std::array::from_fn(|_| vec![f64::NAN; width]);
                    let batch = RiverBatch {
                        player: p,
                        reaches,
                        fold_reaches: [&folds[0], &folds[1]],
                        showdown,
                        fold_pay,
                        check_reach: &check,
                        check_showdown,
                        check_value: &mut check_value,
                        check_mass: &mut check_mass,
                        root_is_ours,
                        values: values.each_mut().map(Vec::as_mut_slice),
                        response_mass: masses.each_mut().map(Vec::as_mut_slice),
                    };
                    if streamed {
                        hands.indexed[p]
                            .as_ref()
                            .unwrap()
                            .batch_streamed::<true>(&hands, batch);
                    } else {
                        hands.batched_river_into(batch);
                        for (actual, reference) in check_value
                            .iter()
                            .zip(&reference_value)
                            .chain(check_mass.iter().zip(&reference_mass))
                        {
                            assert_eq!(
                                actual.to_bits(),
                                reference.to_bits(),
                                "case={case}, seat={p}, root_is_ours={root_is_ours}"
                            );
                        }
                    }
                    if full {
                        let scale = check.iter().sum::<f64>();
                        for i in 0..width {
                            let (mass, value) = direct(i, &check, check_showdown);
                            assert!((check_mass[i] - mass).abs() <= 2e-12 * scale);
                            assert!((check_value[i] - value).abs() <= 2e-12 * scale);
                        }
                    }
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
                        wager_fold_mass::<FULL_WORDS>(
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
