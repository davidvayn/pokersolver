//! Full-width training sweep with a small live set of card marginals.
use super::{
    add, bits, correct_showdowns, direct_fold_mass, le, max, mul, pack, splat, sub, unpack, Four,
    Hands, IndexPlan, Indexed, LiveCombos, OnceCell, RiverBatch, FULL_SCRATCH, FULL_WORDS, ZERO,
};
use crate::cards::Combo;

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
mod pair {
    use core::arch::wasm32::f64x2_extract_lane;
    pub(super) use core::arch::wasm32::{
        f64x2 as pack, f64x2_add as add, f64x2_max as max, f64x2_sub as sub, v128 as Pair,
    };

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
    fn insert(&mut self, high: usize, low: usize, w: pair::Pair) {
        self.cards[high] = pair::add(self.cards[high], w);
        self.cards[low] = pair::add(self.cards[low], w);
        self.total = pair::add(self.total, w);
    }

    #[inline(always)]
    fn remove(&self, high: usize, low: usize, same: pair::Pair) -> [f64; 2] {
        pair::unpack(pair::max(
            pair::add(
                pair::sub(pair::sub(self.total, self.cards[high]), self.cards[low]),
                same,
            ),
            PAIR_ZERO,
        ))
    }
}

impl Indexed {
    pub(in crate::river) fn batch_streamed(&self, hands: &Hands, batch: RiverBatch<'_>) {
        if matches!(&self.plan, IndexPlan::Full(_)) {
            FULL_SCRATCH.with_borrow_mut(|scratch| sweep(hands, batch, scratch.buffers().slots));
        } else {
            self.batch(hands, batch);
        }
    }
}

fn sweep<const S: usize>(hands: &Hands, mut batch: RiverBatch<'_>, packed: &mut [Four; S]) {
    let p = batch.player;
    let q = 1 - p;
    let width = hands.combos[q].len();
    let [a, b, c, d] = batch.reaches;
    let [fold_a, fold_b] = batch.fold_reaches;
    let mut all = Marginal::zero();
    let mut folds = FoldMarginal {
        cards: [PAIR_ZERO; CARDS],
        total: PAIR_ZERO,
    };
    packed[0] = ZERO;
    for (j, (&combo, cell)) in hands.combos[q]
        .iter()
        .zip(&mut packed[1..=width])
        .enumerate()
    {
        // The chance parent masks all board-blocked reaches.
        let reach = pack(a[j] as f32, b[j] as f32, c[j] as f32, d[j] as f32);
        *cell = reach;
        let (high, low) = cards(combo);
        all.insert(high, low, reach, batch.check_reach[j]);
        folds.insert(high, low, pair::pack(fold_a[j], fold_b[j]));
    }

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
    let fold_total = pair::unpack(folds.total);
    let fold_small = fold_total.map(|total| total * 1e-4);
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
    for out in batch
        .values
        .iter_mut()
        .chain(&mut batch.response_mass)
        .chain([&mut batch.check_value, &mut batch.check_mass])
    {
        out.fill(0.0);
    }
    let [first_response, second_response, first_wager, second_wager] = batch.values;
    let [first_mass, second_mass] = batch.response_mass;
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
            let same = hands.same[p][i];
            let same_slot = same.map_or(0, |j| j + 1);
            let same_packed = load(same_slot);
            let same_check = same.map_or(0.0, |j| batch.check_reach[j]);
            let mass = all.remove(high, low, same_packed);
            let weaker = lower.remove(high, low, ZERO);
            let equal = tied.remove(high, low, same_packed);
            let value = add(add(mul(mass, loss), mul(weaker, win)), mul(equal, tie));
            let mut masses = unpack(mass).map(f64::from);
            let mut values = unpack(value).map(f64::from);
            let rare = bits(le(mass, small)) & active;
            if rare != 0 {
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
            }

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
            batch.check_mass[i] = check_mass;
            batch.check_value[i] = check_value;

            let same_fold = same.map_or(PAIR_ZERO, |j| pair::pack(fold_a[j], fold_b[j]));
            let mut folded = folds.remove(high, low, same_fold);
            for lane in 0..2 {
                if folded[lane] <= fold_small[lane] && fold_total[lane] != 0.0 {
                    folded[lane] = direct_fold_mass(
                        hands,
                        p,
                        i,
                        batch.fold_reaches[lane],
                        &fold_support[lane],
                    );
                }
            }
            first_mass[i] = masses[0];
            second_mass[i] = masses[1];
            first_response[i] = values[0];
            second_response[i] = values[1];
            first_wager[i] = folded[0] * batch.fold_pay[0] + values[2];
            second_wager[i] = folded[1] * batch.fold_pay[1] + values[3];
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
