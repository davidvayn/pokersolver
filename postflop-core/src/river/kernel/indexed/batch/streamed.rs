//! Full-width training sweep with a small live set of card marginals.
use super::{
    add, bits, correct_showdowns, direct_fold_mass, le, max, mul, pack, splat, sub, unpack, Four,
    Hands, IndexPlan, Indexed, LiveCombos, OnceCell, RiverBatch, FULL_SCRATCH, FULL_WORDS, ZERO,
};
use crate::cards::Combo;

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
mod pair {
    pub(super) use core::arch::wasm32::{
        f64x2 as pack, f64x2_add as add, f64x2_le as le, f64x2_max as max, f64x2_mul as mul,
        f64x2_splat as splat, f64x2_sub as sub, v128 as Pair,
    };
    use core::arch::wasm32::{f64x2_extract_lane, i64x2_bitmask};

    use core::arch::wasm32::{
        f32x4_demote_f64x2_zero, f64x2_promote_low_f32x4, i32x4_shuffle, i64x2_shuffle, v128_load,
    };

    #[inline(always)]
    pub(super) fn promote_low(values: super::Four) -> Pair {
        f64x2_promote_low_f32x4(values)
    }

    #[inline(always)]
    pub(super) fn promote_high(values: super::Four) -> Pair {
        f64x2_promote_low_f32x4(i64x2_shuffle::<1, 0>(values, values))
    }

    #[inline(always)]
    pub(super) unsafe fn load_reaches(
        reaches: [&[f64]; 4],
        folded: [&[f64]; 2],
        offset: usize,
    ) -> ([super::Four; 2], [Pair; 2]) {
        // SAFETY: The caller verifies that every source contains both rows.
        let load = |v: &[f64]| unsafe { v128_load(v.as_ptr().add(offset).cast()) };
        let [a, b, c, d] = reaches.map(|v| f32x4_demote_f64x2_zero(load(v)));
        let ab = i32x4_shuffle::<0, 4, 1, 5>(a, b);
        let cd = i32x4_shuffle::<0, 4, 1, 5>(c, d);
        let [a, b] = folded.map(load);
        (
            [i64x2_shuffle::<0, 2>(ab, cd), i64x2_shuffle::<1, 3>(ab, cd)],
            [i64x2_shuffle::<0, 2>(a, b), i64x2_shuffle::<1, 3>(a, b)],
        )
    }

    #[inline(always)]
    pub(super) fn bits(mask: Pair) -> u32 {
        i64x2_bitmask(mask) as u32
    }

    #[inline(always)]
    pub(super) fn unpack(v: Pair) -> [f64; 2] {
        [f64x2_extract_lane::<0>(v), f64x2_extract_lane::<1>(v)]
    }
}

#[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
mod pair {
    pub(super) type Pair = [f64; 2];

    #[inline(always)]
    pub(super) const fn pack(a: f64, b: f64) -> Pair {
        [a, b]
    }

    #[inline(always)]
    pub(super) fn unpack(v: Pair) -> [f64; 2] {
        v
    }

    #[inline(always)]
    pub(super) fn add(a: Pair, b: Pair) -> Pair {
        [a[0] + b[0], a[1] + b[1]]
    }

    #[inline(always)]
    pub(super) fn sub(a: Pair, b: Pair) -> Pair {
        [a[0] - b[0], a[1] - b[1]]
    }

    #[inline(always)]
    pub(super) fn max(a: Pair, b: Pair) -> Pair {
        [a[0].max(b[0]), a[1].max(b[1])]
    }

    #[inline(always)]
    pub(super) fn splat(x: f64) -> Pair {
        [x; 2]
    }

    #[inline(always)]
    pub(super) fn mul(a: Pair, b: Pair) -> Pair {
        [a[0] * b[0], a[1] * b[1]]
    }

    #[inline(always)]
    pub(super) fn le(a: Pair, b: Pair) -> Pair {
        std::array::from_fn(|i| if a[i] <= b[i] { -1.0 } else { 0.0 })
    }

    #[inline(always)]
    pub(super) fn promote_low(values: super::Four) -> Pair {
        [f64::from(values[0]), f64::from(values[1])]
    }

    #[inline(always)]
    pub(super) fn promote_high(values: super::Four) -> Pair {
        [f64::from(values[2]), f64::from(values[3])]
    }

    #[inline(always)]
    pub(super) fn bits(mask: Pair) -> u32 {
        u32::from(mask[0].is_sign_negative()) | (u32::from(mask[1].is_sign_negative()) << 1)
    }
}

const CARDS: usize = 64;
const PAIR_ZERO: pair::Pair = pair::pack(0.0, 0.0);

#[inline(always)]
fn cards(combo: Combo) -> (usize, usize) {
    // Valid card codes fit in six bits. Padding omits bounds checks in WASM.
    (
        combo.high as usize & (CARDS - 1),
        combo.low as usize & (CARDS - 1),
    )
}

struct Marginal {
    cards: [Four; CARDS],
    total: Four,
    check_cards: [f64; CARDS],
    check_total: f64,
}

impl Marginal {
    fn zero() -> Self {
        Self {
            cards: [ZERO; CARDS],
            total: ZERO,
            check_cards: [0.0; CARDS],
            check_total: 0.0,
        }
    }

    #[inline(always)]
    fn insert(&mut self, high: usize, low: usize, w: Four, check: f64) {
        self.cards[high] = add(self.cards[high], w);
        self.cards[low] = add(self.cards[low], w);
        self.total = add(self.total, w);
        self.check_cards[high] += check;
        self.check_cards[low] += check;
        self.check_total += check;
    }

    #[inline(always)]
    fn remove(&self, high: usize, low: usize, same: Four) -> Four {
        max(
            add(
                sub(sub(self.total, self.cards[high]), self.cards[low]),
                same,
            ),
            ZERO,
        )
    }

    #[inline(always)]
    fn remove_check(&self, high: usize, low: usize, same: f64) -> f64 {
        (self.check_total - self.check_cards[high] - self.check_cards[low] + same).max(0.0)
    }
}

struct FoldMarginal {
    cards: [pair::Pair; CARDS],
    total: pair::Pair,
}

impl FoldMarginal {
    #[inline(always)]
    fn remove(&self, high: usize, low: usize, same: pair::Pair) -> pair::Pair {
        pair::max(
            pair::add(
                pair::sub(pair::sub(self.total, self.cards[high]), self.cards[low]),
                same,
            ),
            PAIR_ZERO,
        )
    }
}

impl Indexed {
    pub(in crate::river) fn batch_streamed<const OUTPUT_CHECK_MASS: bool>(
        &self,
        hands: &Hands,
        batch: RiverBatch<'_>,
    ) {
        if matches!(&self.plan, IndexPlan::Full(_)) {
            FULL_SCRATCH.with_borrow_mut(|scratch| {
                let packed = scratch.buffers().slots;
                if hands.same_order {
                    sweep::<_, true, OUTPUT_CHECK_MASS>(hands, batch, packed);
                } else {
                    sweep::<_, false, OUTPUT_CHECK_MASS>(hands, batch, packed);
                }
            });
        } else {
            self.batch(hands, batch);
        }
    }
}

fn ingress(hands: &Hands, batch: &RiverBatch<'_>, packed: &mut [Four]) -> (Marginal, FoldMarginal) {
    let q = 1 - batch.player;
    let [a, b, c, d] = batch.reaches;
    let [fold_a, fold_b] = batch.fold_reaches;
    let mut all = Marginal::zero();
    let mut folds = FoldMarginal {
        cards: [PAIR_ZERO; CARDS],
        total: PAIR_ZERO,
    };
    let combos = &hands.combos[q];
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    assert!(batch
        .reaches
        .iter()
        .chain(&batch.fold_reaches)
        .all(|v| v.len() >= combos.len()));
    let mut start = 0;
    for (high, &end) in hands.high_ends[q].iter().enumerate() {
        let end = end as usize;
        let mut high_mass = ZERO;
        let mut high_check = 0.0;
        let mut high_fold = PAIR_ZERO;
        // Canonical combos with the same high card are contiguous. Its
        // accumulator starts from zero and stays in registers for this block.
        let mut insert = |combo: Combo, cell: &mut Four, reach, folded, check| {
            let low = combo.low as usize & (CARDS - 1);
            *cell = reach;
            high_mass = add(high_mass, reach);
            high_check += check;
            high_fold = pair::add(high_fold, folded);
            all.cards[low] = add(all.cards[low], reach);
            all.check_cards[low] += check;
            folds.cards[low] = pair::add(folds.cards[low], folded);
            all.total = add(all.total, reach);
            all.check_total += check;
            folds.total = pair::add(folds.total, folded);
        };
        #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
        let scalar_start = start;
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        let scalar_start = {
            let vector_end = start + ((end - start) & !1);
            let combos = combos[start..vector_end].as_chunks::<2>().0;
            let checks = batch.check_reach[start..vector_end].as_chunks::<2>().0;
            let cells = packed[start..vector_end].as_chunks_mut::<2>().0;
            for (block, ((&[c0, c1], &[check0, check1]), [cell0, cell1])) in
                combos.iter().zip(checks).zip(cells).enumerate()
            {
                // SAFETY: Both rows are inside this high-card block, and the
                // length checks at ingress cover all canonical rows.
                let ([reach0, reach1], [fold0, fold1]) = unsafe {
                    pair::load_reaches(batch.reaches, batch.fold_reaches, start + 2 * block)
                };
                insert(c0, cell0, reach0, fold0, check0);
                insert(c1, cell1, reach1, fold1, check1);
            }
            vector_end
        };
        for j in scalar_start..end {
            let reach = pack(a[j] as f32, b[j] as f32, c[j] as f32, d[j] as f32);
            let folded = pair::pack(fold_a[j], fold_b[j]);
            insert(
                combos[j],
                &mut packed[j],
                reach,
                folded,
                batch.check_reach[j],
            );
        }
        all.cards[high] = high_mass;
        all.check_cards[high] = high_check;
        folds.cards[high] = high_fold;
        start = end;
    }
    (all, folds)
}

fn sweep<const S: usize, const SAME_ORDER: bool, const OUTPUT_CHECK_MASS: bool>(
    hands: &Hands,
    batch: RiverBatch<'_>,
    packed: &mut [Four; S],
) {
    let p = batch.player;
    let q = 1 - p;
    let width = hands.combos[q].len();
    let [fold_a, fold_b] = batch.fold_reaches;
    packed[0] = ZERO;
    let (all, folds) = ingress(hands, &batch, &mut packed[1..=width]);

    let small = mul(all.total, splat(1e-4));
    let active = unpack(all.total)
        .into_iter()
        .zip(&batch.reaches)
        .enumerate()
        .fold(0, |mask, (lane, (total, reach))| {
            let live = total != 0.0 || reach.iter().any(|&w| w != 0.0);
            mask | u32::from(live) << lane
        });
    let check_small = all.check_total * 1e-4;
    let [fold_total_a, fold_total_b] = pair::unpack(folds.total);
    let fold_active = u32::from(fold_total_a != 0.0) | (u32::from(fold_total_b != 0.0) << 1);
    let fold_small = pair::mul(folds.total, pair::splat(1e-4));
    let fold_pay = pair::pack(batch.fold_pay[0], batch.fold_pay[1]);
    let showdown_support: [OnceCell<LiveCombos<FULL_WORDS>>; 4] =
        std::array::from_fn(|_| OnceCell::new());
    let fold_support: [OnceCell<LiveCombos<FULL_WORDS>>; 2] =
        std::array::from_fn(|_| OnceCell::new());
    let check_support = OnceCell::<LiveCombos<FULL_WORDS>>::new();
    let pack_pay = |f: fn([f64; 3]) -> f64| {
        let [a, b, c, d] = batch.showdown.map(|pay| f(pay) as f32);
        pack(a, b, c, d)
    };
    let loss = pack_pay(|pay| pay[0]);
    let win = pack_pay(|pay| pay[2] - pay[0]);
    let tie = pack_pay(|pay| pay[1] - pay[0]);
    let [check_loss, check_tie, check_win] = batch.check_showdown;
    let check_win = check_win - check_loss;
    let check_tie = check_tie - check_loss;
    let [first_response, second_response, first_wager, second_wager] = batch.values;
    let [first_mass, second_mass] = batch.response_mass;
    if OUTPUT_CHECK_MASS {
        clear_blocked(hands, q, [&mut *batch.check_mass]);
    }
    clear_blocked(
        hands,
        q,
        [
            &mut *first_response,
            &mut *second_response,
            &mut *first_wager,
            &mut *second_wager,
            &mut *first_mass,
            &mut *second_mass,
            &mut *batch.check_value,
        ],
    );
    let mut lower = Marginal::zero();
    let mut tied = Marginal::zero();
    let (mut own_start, mut opposing_start) = (0, 0);
    let load = |slot: usize| packed[slot & (S - 1)];
    for group in &hands.groups[p] {
        let tie_start = group.lower_end as usize;
        let tie_end = group.tie_end as usize;
        let prior = &hands.sorted[q][opposing_start..tie_start];
        let opposing_ties = &hands.sorted[q][tie_start..tie_end];
        for hand in prior {
            let (high, low) = cards(hand.combo);
            let j = hand.id();
            lower.insert(high, low, load(j + 1), batch.check_reach[j]);
        }
        for hand in opposing_ties {
            let (high, low) = cards(hand.combo);
            let j = hand.id();
            tied.insert(high, low, load(j + 1), batch.check_reach[j]);
        }
        let own_end = group.own_end as usize;
        for hand in &hands.sorted[p][own_start..own_end] {
            let i = hand.id();
            let (high, low) = cards(hand.combo);
            let same = if SAME_ORDER {
                Some(i)
            } else {
                hands.same[p][i]
            };
            let same_slot = same.map_or(0, |j| j + 1);
            let same_packed = load(same_slot);
            let same_check = same.map_or(0.0, |j| batch.check_reach[j]);
            let mass = all.remove(high, low, same_packed);
            let weaker = lower.remove(high, low, ZERO);
            let equal = tied.remove(high, low, same_packed);
            let value = add(add(mul(mass, loss), mul(weaker, win)), mul(equal, tie));
            let rare = bits(le(mass, small)) & active;
            let (response_mass, response_value, wager_value) = if rare == 0 {
                (
                    pair::promote_low(mass),
                    pair::promote_low(value),
                    pair::promote_high(value),
                )
            } else {
                // Keep both scalar arrays and the extra mass lanes on the
                // cancellation path. Normally only response mass is needed.
                let mut masses = unpack(mass).map(f64::from);
                let mut values = unpack(value).map(f64::from);
                correct_showdowns(
                    hands,
                    p,
                    batch.reaches,
                    batch.showdown,
                    &showdown_support,
                    i,
                    rare,
                    &mut masses,
                    &mut values,
                );
                (
                    pair::pack(masses[0], masses[1]),
                    pair::pack(values[0], values[1]),
                    pair::pack(values[2], values[3]),
                )
            };
            [first_mass[i], second_mass[i]] = pair::unpack(response_mass);
            [first_response[i], second_response[i]] = pair::unpack(response_value);

            let check_mass = all.remove_check(high, low, same_check);
            let (check_mass, check_value) = if check_mass <= check_small {
                if all.check_total == 0.0 {
                    (0.0, 0.0)
                } else {
                    direct_check(
                        hands,
                        p,
                        i,
                        batch.check_reach,
                        batch.check_showdown,
                        &check_support,
                    )
                }
            } else {
                let weaker = lower.remove_check(high, low, 0.0);
                let equal = tied.remove_check(high, low, same_check);
                (
                    check_mass,
                    check_mass * check_loss + weaker * check_win + equal * check_tie,
                )
            };
            if OUTPUT_CHECK_MASS {
                batch.check_mass[i] = check_mass;
            }
            batch.check_value[i] = check_value;

            let same_fold = same.map_or(PAIR_ZERO, |j| pair::pack(fold_a[j], fold_b[j]));
            let folded = folds.remove(high, low, same_fold);
            let rare = pair::bits(pair::le(folded, fold_small)) & fold_active;
            let folded = if rare != 0 {
                correct_folds(hands, p, i, folded, rare, batch.fold_reaches, &fold_support)
            } else {
                folded
            };
            let [left, right] = pair::unpack(pair::add(pair::mul(folded, fold_pay), wager_value));
            first_wager[i] = left;
            second_wager[i] = right;
        }
        // The ties become the start of the next lower prefix. Clear only cards
        // touched by the group and keep their original sorted addition order.
        tied.total = ZERO;
        tied.check_total = 0.0;
        for hand in opposing_ties {
            let (high, low) = cards(hand.combo);
            let j = hand.id();
            lower.insert(high, low, load(j + 1), batch.check_reach[j]);
            tied.cards[high] = ZERO;
            tied.cards[low] = ZERO;
            tied.check_cards[high] = 0.0;
            tied.check_cards[low] = 0.0;
        }
        own_start = own_end;
        opposing_start = tie_end;
    }
}

fn clear_blocked<const N: usize>(hands: &Hands, opposing: usize, mut outputs: [&mut [f64]; N]) {
    if let Some(IndexPlan::Full(plan)) = hands.indexed[opposing].as_ref().map(|x| &x.plan) {
        // The opposite-direction plan records our board-blocked rows. Every
        // other row is overwritten by the rank sweep, including inactive lanes.
        for (word, &blocked) in plan.blocked.iter().enumerate() {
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

#[cold]
fn correct_folds(
    hands: &Hands,
    p: usize,
    i: usize,
    folded: pair::Pair,
    rare: u32,
    reaches: [&[f64]; 2],
    support: &[OnceCell<LiveCombos<FULL_WORDS>>; 2],
) -> pair::Pair {
    let mut folded = pair::unpack(folded);
    let mut rare = rare;
    while rare != 0 {
        let lane = rare.trailing_zeros() as usize;
        folded[lane] = direct_fold_mass(hands, p, i, reaches[lane], &support[lane]);
        rare &= rare - 1;
    }
    pair::pack(folded[0], folded[1])
}

#[cold]
fn direct_check(
    hands: &Hands,
    player: usize,
    i: usize,
    reach: &[f64],
    pay: [f64; 3],
    support: &OnceCell<LiveCombos<FULL_WORDS>>,
) -> (f64, f64) {
    let rank = hands.ranks[player][i];
    let opposing_ranks = &hands.ranks[1 - player];
    let live = support.get_or_init(|| LiveCombos::collect(reach));
    let (mut mass, mut value) = (0.0, 0.0);
    live.each_compatible(hands, player, i, |j| {
        let other = opposing_ranks[j];
        let outcome = usize::from(rank >= other) + usize::from(rank > other);
        mass += reach[j];
        value += reach[j] * pay[outcome];
    });
    (mass, value)
}
