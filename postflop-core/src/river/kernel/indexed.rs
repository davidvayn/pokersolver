//! Compile card marginal additions once per board. Slots are either zero,
//! an opponent reach, or a sum of earlier slots. Keep the original addition
//! order even for cards shared by many holdings.
use super::Hands;
use std::cell::RefCell;

mod batch;
pub(in crate::river) use batch::batch_scratch_bytes;

pub(super) const MAX_HANDS: usize = 256;
const MAX_SLOTS: usize = 2048;

// Choosing the index changes arithmetic on the batched schedule. Keep a
// fixed header allowance across wasm32 and native targets. Reserve the
// difference above the original 64 bytes for both directions of every
// unordered river board, even when only some plans fit.
const BATCH_HEADER: usize = 96;
const EXTRA_HEADER: usize = BATCH_HEADER - 64;
const _: () = assert!(size_of::<Indexed>() <= BATCH_HEADER);
pub(in crate::river) const BATCH_INDEX_RESERVE: u64 = (EXTRA_HEADER * 2 * (49 * 48 / 2)) as u64;

struct Scratch {
    slots: [f64; MAX_SLOTS],
    prefix: [f64; MAX_HANDS + 1],
}

thread_local! {
    // Terminal evaluation is synchronous and cannot recurse. Each lane can
    // reuse its own scratch, writing every slot that the current plan reads.
    static SCRATCH: RefCell<Scratch> = const {
        RefCell::new(Scratch {
            slots: [0.0; MAX_SLOTS],
            prefix: [0.0; MAX_HANDS + 1],
        })
    };
}

trait Slot: Copy + Into<usize> {
    fn encode(slot: u16) -> Self;

    #[inline(always)]
    fn read<T: Copy>(self, slots: &[T; MAX_SLOTS]) -> T {
        // The builder checks every slot at compile time. Masking the 11-bit
        // offset lets WASM omit bounds branches without unchecked accesses.
        const { assert!(MAX_SLOTS.is_power_of_two()) }
        debug_assert!(self.into() < MAX_SLOTS);
        slots[self.into() & (MAX_SLOTS - 1)]
    }
}

impl Slot for u8 {
    fn encode(slot: u16) -> Self {
        slot as u8
    }
}

impl Slot for u16 {
    fn encode(slot: u16) -> Self {
        slot
    }
}

struct Row<I> {
    own: u8,
    same: I,
    all: [I; 2],
    start: I,
    lower: [I; 2],
}

impl Row<u16> {
    fn encode<I: Slot>(&self) -> Row<I> {
        Row {
            own: self.own,
            same: I::encode(self.same),
            all: self.all.map(I::encode),
            start: I::encode(self.start),
            lower: self.lower.map(I::encode),
        }
    }
}

struct Tie<I> {
    cards: [I; 2],
    total: I,
}

impl Tie<u16> {
    fn is_zero(&self, same: u16) -> bool {
        // The first card may cancel the whole group before the identical
        // holding cancels the other marginal. Preserve subtraction order.
        (self.total == self.cards[0] && self.cards[1] == same)
            || (self.total == self.cards[1] && self.cards[0] == 0 && same == 0)
    }

    fn encode<I: Slot>(&self) -> Tie<I> {
        Tie {
            cards: self.cards.map(I::encode),
            total: I::encode(self.total),
        }
    }
}

#[repr(C, packed)]
struct Sum<I> {
    left: I,
    right: u8,
}

struct Plan<I> {
    rows: Box<[Row<I>]>,
    ties: Box<[Tie<I>]>,
    sums: Box<[Sum<I>]>,
}

pub(super) struct Indexed {
    plan: IndexPlan,
    mass_sums: u16,
    blocked: [u64; MAX_HANDS / 64],
}

enum IndexPlan {
    Compact(Plan<u8>),
    Wide(Plan<u16>),
}

struct Builder {
    width: usize,
    sums: Vec<Sum<u16>>,
    previous: [(u16, u16); MAX_SLOTS],
}
impl Builder {
    fn cards(&mut self, slots: &mut [u16; 52], h: super::Ranked) -> Option<()> {
        for c in h.combo.cards() {
            let slot = &mut slots[c as usize];
            *slot = self.add(*slot, h.id() as u8)?;
        }
        Some(())
    }

    fn add(&mut self, a: u16, b: u8) -> Option<u16> {
        if a == 0 {
            return Some(u16::from(b) + 1);
        }
        // Lower and tied sums often repeat a canonical card prefix.
        let (rhs, slot) = self.previous[a as usize];
        if rhs == u16::from(b) + 1 {
            return Some(slot);
        }
        let next = self.width + self.sums.len() + 1;
        if next >= MAX_SLOTS {
            return None;
        }
        self.sums.push(Sum { left: a, right: b });
        self.previous[a as usize] = (u16::from(b) + 1, next as u16);
        Some(next as u16)
    }
}

impl Indexed {
    #[cfg(test)]
    pub(super) fn is_wide(&self) -> bool {
        matches!(self.plan, IndexPlan::Wide(_))
    }

    pub(super) fn compile(h: &Hands, p: usize) -> Option<Box<Self>> {
        let q = 1 - p;
        let width = h.combos[q].len();
        let own_width = h.combos[p].len();
        if width > MAX_HANDS || own_width > MAX_HANDS || h.narrow[p].is_some() {
            return None;
        }
        let mut b = Builder {
            width,
            sums: Vec::new(),
            previous: [(0, 0); MAX_SLOTS],
        };
        let mut all = [0; 52];
        let mut blocked = [0; MAX_HANDS / 64];
        for (j, c) in h.combos[q].iter().enumerate() {
            if h.valid[q][j] {
                for card in c.cards() {
                    let slot = &mut all[card as usize];
                    *slot = b.add(*slot, j as u8)?;
                }
            } else {
                blocked[j / 64] |= 1u64 << (j % 64);
            }
        }
        let mass_sums = b.sums.len();
        let mut rows = Vec::with_capacity(h.sorted[p].len());
        let mut tied_rows = Vec::new();
        let mut ties = Vec::new();
        let mut lower = [0; 52];
        let mut cursor = 0;
        let mut own = 0;
        for group in &h.groups[p] {
            let start = group.lower_end as usize;
            for hand in &h.sorted[q][cursor..start] {
                b.cards(&mut lower, *hand)?;
            }
            cursor = start;
            let mut tied = [0; 52];
            let mut total = 0;
            for hand in &h.sorted[q][start..group.tie_end as usize] {
                total = b.add(total, hand.id() as u8)?;
                b.cards(&mut tied, *hand)?;
            }
            for hand in &h.sorted[p][own..group.own_end as usize] {
                let i = hand.id();
                let cards = hand.combo.cards();
                let same = h.same[p][i].map_or(0, |j| j as u16 + 1);
                let row = Row {
                    own: i as u8,
                    same,
                    all: cards.map(|c| all[c as usize]),
                    start: start as u16,
                    lower: cards.map(|c| lower[c as usize]),
                };
                let tie = Tie {
                    cards: cards.map(|c| tied[c as usize]),
                    total,
                };
                if tie.is_zero(same) {
                    rows.push(row);
                } else {
                    tied_rows.push(row);
                    ties.push(tie);
                }
            }
            own = group.own_end as usize;
        }
        rows.extend(tied_rows);

        // Reclaim space from blocker-removed rows and shared rank groups.
        // The projection includes 32 bytes per root row plus board metadata.
        let base = size_of_val(h.valid[p].as_ref())
            + size_of_val(h.ranks[p].as_ref())
            + size_of_val(h.sorted[p].as_ref())
            + size_of_val(h.groups[p].as_ref());
        // A flop-root river kernel is shared by two ordered contexts. Of
        // their combined 3 KiB metadata allowance, use at most 896 bytes
        // per direction. Single-context kernels have only 2 KiB in total.
        let metadata = if h.flop_root { 896 } else { 384 };
        let budget = (32 + h.extra_index_bytes_per_hand) * own_width + metadata - base;
        let allowance = if h.batched {
            (budget + EXTRA_HEADER).checked_sub(BATCH_HEADER)?
        } else {
            budget.checked_sub(size_of::<Indexed>())?
        };
        let plan = if width + b.sums.len() <= u8::MAX as usize {
            IndexPlan::Compact(Plan::compile(&rows, &ties, b.sums, allowance)?)
        } else {
            IndexPlan::Wide(Plan::compile(&rows, &ties, b.sums, allowance)?)
        };
        Some(Box::new(Self {
            plan,
            mass_sums: mass_sums as u16,
            blocked,
        }))
    }

    #[inline]
    fn totals(&self, valid: &[bool], reach: &[f64]) -> (f64, f64) {
        let full = match reach.len() {
            32 => <&[f64; 32]>::try_from(reach).unwrap().iter().sum::<f64>(),
            64 => <&[f64; 64]>::try_from(reach).unwrap().iter().sum::<f64>(),
            128 => <&[f64; 128]>::try_from(reach).unwrap().iter().sum::<f64>(),
            256 => <&[f64; 256]>::try_from(reach).unwrap().iter().sum::<f64>(),
            _ => reach.iter().sum::<f64>(),
        };
        // Chance traversal normally zeros board-blocked hands. In that case
        // both thresholds share the same canonical sum. A supplied nonzero
        // blocked weight still affects only the direct-payoff threshold.
        for (word, &blocked) in self
            .blocked
            .iter()
            .take(reach.len().div_ceil(64))
            .enumerate()
        {
            let mut blocked = blocked;
            while blocked != 0 {
                let j = word * 64 + blocked.trailing_zeros() as usize;
                if reach[j] != 0.0 {
                    let total = reach
                        .iter()
                        .zip(valid)
                        .filter(|(_, &live)| live)
                        .fold(0.0, |sum, (&weight, _)| sum + weight);
                    return (total, full);
                }
                blocked &= blocked - 1;
            }
        }
        (full, full)
    }

    pub(super) fn fold<const ADD_TO_CALL: bool>(
        &self,
        h: &Hands,
        p: usize,
        reach: &[f64],
        payoff: f64,
        out: &mut [f64],
        masses: &mut [f64],
    ) {
        if !ADD_TO_CALL {
            masses.fill(0.0);
        }
        let (total, _) = self.totals(&h.valid[1 - p], reach);
        if total == 0.0 || (ADD_TO_CALL && payoff == 0.0) {
            if ADD_TO_CALL {
                for v in out {
                    *v += 0.0;
                }
            }
            return;
        }
        SCRATCH.with_borrow_mut(|scratch| {
            let w = &mut scratch.slots;
            let small = total * 1e-4;
            let count = self.mass_sums as usize;
            match &self.plan {
                IndexPlan::Compact(plan) => plan
                    .fold::<ADD_TO_CALL>(h, p, reach, payoff, out, masses, w, count, total, small),
                IndexPlan::Wide(plan) => plan
                    .fold::<ADD_TO_CALL>(h, p, reach, payoff, out, masses, w, count, total, small),
            }
        });
        if !ADD_TO_CALL && masses.iter().any(|&m| m != 0.) {
            for (v, &m) in out.iter_mut().zip(masses.iter()) {
                *v = m * payoff;
            }
        }
    }

    pub(super) fn values(
        &self,
        h: &Hands,
        p: usize,
        reach: &[f64],
        pay: [f64; 3],
        out: &mut [f64],
        masses: &mut [f64],
    ) {
        let q = 1 - p;
        let (total, full) = self.totals(&h.valid[q], reach);
        if total == 0.0 {
            return;
        }
        // The direct-payoff threshold uses the full input, including any
        // board-blocked weights. The mass threshold uses only valid hands.
        let small = full * 1e-4;
        let mass_small = total * 1e-4;
        masses.fill(0.0);
        SCRATCH.with_borrow_mut(|Scratch { slots, prefix }| {
            let mut sum = 0.0;
            for (cell, hand) in prefix[1..].iter_mut().zip(&h.sorted[q]) {
                sum += reach[hand.id()];
                *cell = sum;
            }
            match &self.plan {
                IndexPlan::Compact(plan) => plan.showdown(
                    h, p, reach, pay, out, masses, slots, prefix, total, small, mass_small,
                ),
                IndexPlan::Wide(plan) => plan.showdown(
                    h, p, reach, pay, out, masses, slots, prefix, total, small, mass_small,
                ),
            }
        });
        if masses.iter().all(|&m| m == 0.0) {
            out.fill(0.0);
        }
    }
}

impl<I: Slot> Plan<I> {
    fn compile(
        rows: &[Row<u16>],
        ties: &[Tie<u16>],
        sums: Vec<Sum<u16>>,
        budget: usize,
    ) -> Option<Self> {
        if rows.len() * size_of::<Row<I>>()
            + ties.len() * size_of::<Tie<I>>()
            + sums.len() * size_of::<Sum<I>>()
            > budget
        {
            return None;
        }
        Some(Self {
            rows: rows.iter().map(Row::encode).collect(),
            ties: ties.iter().map(Tie::encode).collect(),
            sums: sums
                .into_iter()
                .map(|s| Sum {
                    left: I::encode(s.left),
                    right: s.right,
                })
                .collect(),
        })
    }

    #[inline]
    fn fill_slots(reach: &[f64], sums: &[Sum<I>], w: &mut [f64; MAX_SLOTS]) {
        let start = reach.len() + 1;
        w[1..start].copy_from_slice(reach);
        Self::add_sums(w, start, sums, |a, b| a + b);
    }

    #[inline(always)]
    fn add_sums<T: Copy>(
        slots: &mut [T; MAX_SLOTS],
        start: usize,
        sums: &[Sum<I>],
        add: impl Fn(T, T) -> T,
    ) {
        // Each right operand is a private hand. The left operand can
        // reference either a private hand or a previously computed sum.
        assert!(start + sums.len() <= MAX_SLOTS);
        for (k, sum) in sums.iter().enumerate() {
            let left = sum.left;
            let right = usize::from(sum.right) + 1;
            slots[start + k] = add(left.read(slots), slots[right]);
        }
    }

    fn fold<const ADD_TO_CALL: bool>(
        &self,
        h: &Hands,
        p: usize,
        reach: &[f64],
        payoff: f64,
        out: &mut [f64],
        masses: &mut [f64],
        w: &mut [f64; MAX_SLOTS],
        count: usize,
        total: f64,
        small: f64,
    ) {
        Self::fill_slots(reach, &self.sums[..count], w);
        for row in &self.rows {
            let i = row.own as usize;
            let [a, b] = row.all;
            let m = total - a.read(w) - b.read(w) + row.same.read(w);
            let mass = if m <= small {
                h.direct_mass(p, i, reach)
            } else {
                m
            };
            if ADD_TO_CALL {
                // Only valid rows can have a nonzero call or fold value.
                // The initial +0 keeps even an all-zero fold positive.
                out[i] = (0.0 + mass * payoff) + out[i];
            } else {
                masses[i] = mass;
            }
        }
    }

    fn showdown(
        &self,
        h: &Hands,
        p: usize,
        reach: &[f64],
        pay: [f64; 3],
        out: &mut [f64],
        masses: &mut [f64],
        w: &mut [f64; MAX_SLOTS],
        prefix: &[f64; MAX_HANDS + 1],
        total: f64,
        small: f64,
        mass_small: f64,
    ) {
        Self::fill_slots(reach, &self.sums, w);
        let (zero_ties, tied) = self.rows.split_at(self.rows.len() - self.ties.len());
        Self::showdown_rows::<false>(
            zero_ties,
            &[],
            h,
            p,
            reach,
            pay,
            out,
            masses,
            w,
            prefix,
            total,
            small,
            mass_small,
        );
        Self::showdown_rows::<true>(
            tied, &self.ties, h, p, reach, pay, out, masses, w, prefix, total, small, mass_small,
        );
    }

    fn showdown_rows<const TIES: bool>(
        rows: &[Row<I>],
        ties: &[Tie<I>],
        h: &Hands,
        p: usize,
        reach: &[f64],
        pay: [f64; 3],
        out: &mut [f64],
        masses: &mut [f64],
        w: &[f64; MAX_SLOTS],
        prefix: &[f64; MAX_HANDS + 1],
        total: f64,
        small: f64,
        mass_small: f64,
    ) {
        let win = pay[2] - pay[0];
        let tie = pay[1] - pay[0];
        let empty_tie = 0.0 * tie;
        let remove =
            |mass: f64, [a, b]: [I; 2], same: f64| (mass - a.read(w) - b.read(w) + same).max(0.0);
        for (j, row) in rows.iter().enumerate() {
            let i = row.own as usize;
            let same = row.same.read(w);
            let mut m = remove(total, row.all, same);
            if m <= mass_small {
                m = h.direct_mass(p, i, reach)
            }
            masses[i] = m;
            out[i] = if m > 0.0 && m <= small {
                h.direct_value(p, i, reach, pay)
            } else {
                // Rank prefixes are compiled from the opposing valid rows
                // and their index cannot exceed MAX_HANDS.
                let lower = prefix[row.start.into()];
                m * pay[0]
                    + remove(lower, row.lower, 0.0) * win
                    + if TIES {
                        // Each row in the tied suffix has its own Tie.
                        let group = &ties[j];
                        remove(group.total.read(w), group.cards, same) * tie
                    } else {
                        empty_tie
                    }
            };
        }
    }
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
mod paired {
    use super::*;
    use core::arch::wasm32::*;

    struct PairScratch {
        slots: [v128; MAX_SLOTS],
        prefix: [v128; MAX_HANDS + 1],
    }

    const ZERO: v128 = f64x2(0.0, 0.0);

    thread_local! {
        // Each slot keeps the two sibling reaches together. Its lane always
        // follows the same dependency chain as the corresponding scalar slot.
        static PAIR_SCRATCH: RefCell<PairScratch> = const {
            RefCell::new(PairScratch {
                slots: [ZERO; MAX_SLOTS],
                prefix: [ZERO; MAX_HANDS + 1],
            })
        };
    }

    struct Inputs<'a> {
        hands: &'a Hands,
        player: usize,
        reach: [&'a [f64]; 2],
        total: v128,
        mass_small: v128,
        value_small: v128,
    }

    impl Indexed {
        pub(in super::super) fn try_pair(
            &self,
            h: &Hands,
            p: usize,
            reach: [&[f64]; 2],
            payoffs: [[f64; 3]; 2],
            showdown: bool,
            out: &mut [&mut [f64]; 2],
            masses: &mut [&mut [f64]; 2],
        ) -> bool {
            let q = 1 - p;
            for (weights, pay) in reach.into_iter().zip(payoffs) {
                let mut live = weights.iter().filter(|v| v.to_bits() != 0);
                let Some(first) = live.next() else {
                    return false;
                };
                if pay.iter().all(|&v| v == 0.0) {
                    return false;
                }
                // Preserve the scalar singleton specialization, including
                // small masses that the general indexed payoff may round.
                if showdown
                    && h.sorted[q].len() > h.max_blocked[q]
                    && pay[0] < pay[1]
                    && pay[0] < pay[2]
                    && *first > 0.0
                    && live.next().is_none()
                {
                    return false;
                }
            }
            PAIR_SCRATCH.with_borrow_mut(|scratch| {
                let [left, right] = reach;
                let len = h.combos[q].len();
                assert_eq!(left.len(), len);
                assert_eq!(right.len(), len);
                let mut full = ZERO;
                for (slot, (&a, &b)) in scratch.slots[1..=len]
                    .iter_mut()
                    .zip(left.iter().zip(right))
                {
                    let weights = f64x2(a, b);
                    *slot = weights;
                    full = f64x2_add(full, weights);
                }
                let total = self.pair_total(&scratch.slots, &h.valid[q], full);
                // Scalar zero-reach and nonfinite paths keep their existing
                // behavior, including which output buffers they write.
                let [a, b] = split(total);
                let [c, d] = split(full);
                if a <= 0.0 || b <= 0.0 || !c.is_finite() || !d.is_finite() {
                    return false;
                }
                for (values, weights) in out.iter_mut().zip(masses.iter_mut()) {
                    values.fill(0.0);
                    weights.fill(0.0);
                }
                let scale = f64x2_splat(1e-4);
                let inputs = Inputs {
                    hands: h,
                    player: p,
                    reach,
                    total,
                    mass_small: f64x2_mul(total, scale),
                    value_small: f64x2_mul(full, scale),
                };
                let mass_sums = self.mass_sums as usize;
                match &self.plan {
                    IndexPlan::Compact(plan) => {
                        plan.pair(&inputs, payoffs, showdown, out, masses, scratch, mass_sums);
                    }
                    IndexPlan::Wide(plan) => {
                        plan.pair(&inputs, payoffs, showdown, out, masses, scratch, mass_sums);
                    }
                }
                true
            })
        }

        fn pair_total(&self, slots: &[v128; MAX_SLOTS], valid: &[bool], full: v128) -> v128 {
            for (word, &blocked) in self
                .blocked
                .iter()
                .take(valid.len().div_ceil(64))
                .enumerate()
            {
                let mut blocked = blocked;
                while blocked != 0 {
                    let j = word * 64 + blocked.trailing_zeros() as usize;
                    if v128_any_true(f64x2_ne(slots[j + 1], ZERO)) {
                        return slots[1..]
                            .iter()
                            .zip(valid)
                            .filter(|&(_, &live)| live)
                            .fold(ZERO, |sum, (&next, _)| f64x2_add(sum, next));
                    }
                    blocked &= blocked - 1;
                }
            }
            full
        }
    }

    #[inline(always)]
    fn split(pair: v128) -> [f64; 2] {
        [f64x2_extract_lane::<0>(pair), f64x2_extract_lane::<1>(pair)]
    }

    impl Inputs<'_> {
        #[inline(always)]
        fn mass(&self, value: v128, i: usize) -> v128 {
            let mask = i64x2_bitmask(f64x2_le(value, self.mass_small));
            if mask == 0 {
                return value;
            }
            let mut lanes = split(value);
            for (lane, value) in lanes.iter_mut().enumerate() {
                if mask & (1 << lane) != 0 {
                    *value = self.hands.direct_mass(self.player, i, self.reach[lane]);
                }
            }
            f64x2(lanes[0], lanes[1])
        }

        #[cold]
        fn rare_values(
            &self,
            mass: v128,
            value: v128,
            i: usize,
            payoffs: [[f64; 3]; 2],
        ) -> [f64; 2] {
            let mut lanes = split(value);
            for (lane, m) in split(mass).into_iter().enumerate() {
                if m > 0.0 && m <= split(self.value_small)[lane] {
                    lanes[lane] =
                        self.hands
                            .direct_value(self.player, i, self.reach[lane], payoffs[lane]);
                }
            }
            lanes
        }
    }

    #[inline(always)]
    fn blocker<I: Slot>(m: v128, [a, b]: [I; 2], same: v128, slots: &[v128; MAX_SLOTS]) -> v128 {
        // A row can only reference reach or sum slots of its own plan.
        let (a, b) = (a.read(slots), b.read(slots));
        f64x2_add(f64x2_sub(f64x2_sub(m, a), b), same)
    }

    impl<I: Slot> Plan<I> {
        fn pair(
            &self,
            inputs: &Inputs<'_>,
            payoffs: [[f64; 3]; 2],
            showdown: bool,
            out: &mut [&mut [f64]; 2],
            masses: &mut [&mut [f64]; 2],
            scratch: &mut PairScratch,
            mass_sums: usize,
        ) {
            let start = inputs.reach[0].len() + 1;
            let sums = if showdown {
                &self.sums
            } else {
                &self.sums[..mass_sums]
            };
            Self::add_sums(&mut scratch.slots, start, sums, |a, b| f64x2_add(a, b));
            let slots = &scratch.slots;
            if showdown {
                let mut sum = ZERO;
                for (cell, hand) in scratch.prefix[1..]
                    .iter_mut()
                    .zip(&inputs.hands.sorted[1 - inputs.player])
                {
                    // Every ranked hand originates in the current support.
                    sum = f64x2_add(sum, slots[hand.id() + 1]);
                    *cell = sum;
                }
                let (zero_ties, tied) = self.rows.split_at(self.rows.len() - self.ties.len());
                Self::pair_rows::<false>(zero_ties, &[], inputs, payoffs, out, masses, scratch);
                Self::pair_rows::<true>(tied, &self.ties, inputs, payoffs, out, masses, scratch);
                for (out, masses) in out.iter_mut().zip(masses) {
                    if masses.iter().all(|&m| m == 0.0) {
                        out.fill(0.0);
                    }
                }
            } else {
                for row in &self.rows {
                    let i = row.own as usize;
                    let same = row.same.read(slots);
                    let compatible = blocker(inputs.total, row.all, same, slots);
                    let [a, b] = split(inputs.mass(compatible, i));
                    masses[0][i] = a;
                    masses[1][i] = b;
                }
                // Scalar folds multiply the complete row, including blocked
                // zeros, only if at least one compatible hand has mass.
                for ((out, masses), pay) in out.iter_mut().zip(masses).zip(payoffs) {
                    if masses.iter().any(|&m| m != 0.0) {
                        for (v, &m) in out.iter_mut().zip(masses.iter()) {
                            *v = m * pay[0];
                        }
                    }
                }
            }
        }

        fn pair_rows<const TIES: bool>(
            rows: &[Row<I>],
            ties: &[Tie<I>],
            inputs: &Inputs<'_>,
            payoffs: [[f64; 3]; 2],
            out: &mut [&mut [f64]; 2],
            masses: &mut [&mut [f64]; 2],
            scratch: &PairScratch,
        ) {
            let slots = &scratch.slots;
            let pay = [0, 1, 2].map(|a| f64x2(payoffs[0][a], payoffs[1][a]));
            let win = f64x2_sub(pay[2], pay[0]);
            let tie = f64x2_sub(pay[1], pay[0]);
            let empty_tie = f64x2_mul(ZERO, tie);
            for (j, row) in rows.iter().enumerate() {
                let i = row.own as usize;
                // The builder's original-reach and prefix indices are bounded.
                let same = row.same.read(slots);
                let prefix = scratch.prefix[row.start.into()];
                let compatible = f64x2_max(blocker(inputs.total, row.all, same, slots), ZERO);
                // Full reach includes the valid reach. Only the rare lanes can
                // need either direct sum, so the common case needs one test.
                let rare = v128_any_true(f64x2_le(compatible, inputs.value_small));
                let mass = if rare {
                    inputs.mass(compatible, i)
                } else {
                    compatible
                };
                let [a, b] = split(mass);
                masses[0][i] = a;
                masses[1][i] = b;
                let lower = f64x2_max(blocker(prefix, row.lower, ZERO, slots), ZERO);
                let tie_value = if TIES {
                    // Every row in the tied suffix has its own Tie.
                    let group = &ties[j];
                    let total = group.total.read(slots);
                    f64x2_mul(
                        f64x2_max(blocker(total, group.cards, same, slots), ZERO),
                        tie,
                    )
                } else {
                    empty_tie
                };
                let value = f64x2_add(
                    f64x2_add(f64x2_mul(mass, pay[0]), f64x2_mul(lower, win)),
                    tie_value,
                );
                let [a, b] = if rare {
                    inputs.rare_values(mass, value, i, payoffs)
                } else {
                    split(value)
                };
                out[0][i] = a;
                out[1][i] = b;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{cards::Combo, game::ComboWeight, GameSpec};
    use std::sync::Arc;

    #[test]
    fn second_blocker_does_not_remove_a_tie_rounding_residual() {
        let fixtures: serde_json::Value =
            serde_json::from_str(include_str!("../../../../data/postflop/reference-v1.json"))
                .unwrap();
        let mut spec: GameSpec =
            serde_json::from_value(fixtures["fixtures"][0]["game"].clone()).unwrap();
        spec.board = vec![0, 4, 8, 12, 16];
        let same = Combo::new(11, 10);
        let tied = Combo::new(30, 10);
        let stronger = Combo::new(31, 20);
        let unit = |c: Combo| ComboWeight {
            combo_key: c.key() as u16,
            weight: 1.0,
        };
        spec.ranges = [
            vec![unit(same)],
            [same, tied, stronger]
                .into_iter()
                .chain(
                    [1, 2, 3, 5, 6, 7, 9, 13, 14, 15, 17, 18, 19, 21, 22]
                        .map(|card| Combo::new(20, card)),
                )
                .map(unit)
                .collect(),
        ];
        let game = spec.validate().unwrap();
        let hands = Hands::new(
            Arc::new(super::super::Support::new(&game)),
            &game.spec.board,
        );
        let plan = hands.indexed[0].as_ref().unwrap();
        let IndexPlan::Compact(plan) = &plan.plan else {
            panic!("expected a compact plan");
        };
        assert_eq!(plan.ties.len(), 1);

        let identical_reach = 1e-20_f64;
        let reach: Vec<_> = hands.combos[1]
            .iter()
            .map(|&c| match c {
                c if c == same => identical_reach,
                c if c == tied => 0.5,
                c if c == stronger => 0.125,
                _ => 0.0,
            })
            .collect();
        let pay = [0.0, 1.0, 2.0];
        let mut expected = [0.0];
        hands.sweep(0, &reach, pay, true, &mut expected, &mut [0.0]);
        let actual = hands.values(0, &reach, pay, true);
        assert_eq!(expected[0].to_bits(), identical_reach.to_bits());
        assert_eq!(actual[0].to_bits(), expected[0].to_bits());
    }
}
