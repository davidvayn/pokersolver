//! Compile card marginal additions once per board. Slots are either zero,
//! an opponent reach, or a sum of earlier slots. Keep the original addition
//! order even for cards shared by many holdings.
use super::Hands;
use std::cell::RefCell;

const COMPACT: usize = 256;
const WIDE: usize = 512;

struct Scratch {
    slots: [f64; WIDE],
    prefix: [f64; 129],
}

thread_local! {
    // Terminal evaluation is synchronous and cannot recurse. Each lane can
    // reuse its own scratch, writing every slot that the current plan reads.
    static SCRATCH: RefCell<Scratch> = const {
        RefCell::new(Scratch { slots: [0.0; WIDE], prefix: [0.0; 129] })
    };
}

struct Row {
    own: u8,
    same: u8,
    all: [u8; 2],
    start: u8,
    lower: [u8; 2],
    tied: [u8; 2],
    tie: u8,
    // The ninth bits of all, lower, tied and tie, in that order.
    upper: u8,
}

impl Row {
    #[inline]
    fn slot<const SLOTS: usize>(&self, low: u8, bit: usize) -> usize {
        let high = if SLOTS == WIDE {
            (usize::from(self.upper) >> bit & 1) << 8
        } else {
            0
        };
        high | usize::from(low)
    }
}

pub(super) struct Indexed {
    rows: Box<[Row]>,
    sums: Box<[u16]>,
    mass_sums: u16,
    zero_ties: u8,
    blocked: [u64; 2],
}

struct Builder {
    width: usize,
    sums: Vec<(u16, u8)>,
    previous: [(u8, u16); WIDE],
}
impl Builder {
    fn cards(&mut self, slots: &mut [u16; 52], h: super::Ranked) -> Option<()> {
        for c in h.combo.cards() {
            let slot = &mut slots[c as usize];
            *slot = self.add(*slot, (h.id() + 1) as u8)?;
        }
        Some(())
    }
    fn add(&mut self, a: u16, b: u8) -> Option<u16> {
        if a == 0 {
            return Some(u16::from(b));
        }
        // Lower and tied sums often repeat a canonical card prefix.
        let (rhs, slot) = self.previous[a as usize];
        if rhs == b {
            return Some(slot);
        }
        let next = self.width + self.sums.len() + 1;
        if next >= WIDE {
            return None;
        }
        self.sums.push((a, b));
        self.previous[a as usize] = (b, next as u16);
        Some(next as u16)
    }
}

impl Indexed {
    #[inline]
    pub(super) fn is_wide(&self, width: usize) -> bool {
        width + self.sums.len() >= COMPACT
    }

    pub(super) fn compile(h: &Hands, p: usize) -> Option<Box<Self>> {
        let q = 1 - p;
        let width = h.combos[q].len();
        if width > 128 || h.combos[p].len() > 255 || h.narrow[p].is_some() {
            return None;
        }
        let mut b = Builder {
            width,
            sums: Vec::new(),
            previous: [(0, 0); WIDE],
        };
        let mut all = [0; 52];
        let mut blocked = [0; 2];
        for (j, c) in h.combos[q].iter().enumerate() {
            if h.valid[q][j] {
                for card in c.cards() {
                    let slot = &mut all[card as usize];
                    *slot = b.add(*slot, (j + 1) as u8)?;
                }
            } else {
                blocked[j / 64] |= 1u64 << (j % 64);
            }
        }
        let mass_sums = b.sums.len();
        let mut rows = Vec::with_capacity(h.sorted[p].len());
        let mut zero_ties = 0;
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
            let mut tie = 0;
            for hand in &h.sorted[q][start..group.tie_end as usize] {
                tie = b.add(tie, (hand.id() + 1) as u8)?;
                b.cards(&mut tied, *hand)?;
            }
            for hand in &h.sorted[p][own..group.own_end as usize] {
                let i = hand.id();
                let cards = hand.combo.cards();
                let all = cards.map(|c| all[c as usize]);
                let lower = cards.map(|c| lower[c as usize]);
                let tied = cards.map(|c| tied[c as usize]);
                let same = h.same[p][i].map_or(0, |j| (j + 1) as u8);
                let high = |slot: u16, bit| ((slot >> 8) as u8) << bit;
                let row = Row {
                    own: i as u8,
                    same,
                    all: all.map(|slot| slot as u8),
                    start: cursor as u8,
                    lower: lower.map(|slot| slot as u8),
                    tied: tied.map(|slot| slot as u8),
                    tie: tie as u8,
                    upper: high(all[0], 0)
                        | high(all[1], 1)
                        | high(lower[0], 2)
                        | high(lower[1], 3)
                        | high(tied[0], 4)
                        | high(tied[1], 5)
                        | high(tie, 6),
                };
                // The first card may cancel the whole group before the
                // identical holding cancels the other card's marginal.
                // With no first-card marginal, the second card can also
                // cancel the whole group. Preserve this subtraction order.
                rows.push(row);
                if (tie == tied[0] && tied[1] == u16::from(same))
                    || (tie == tied[1] && tied[0] == 0 && same == 0)
                {
                    let tail = rows.len() - 1;
                    rows.swap(zero_ties, tail);
                    zero_ties += 1;
                }
            }
            own = group.own_end as usize;
        }
        // The base hand data uses at most 16 of the 32 bytes per row.
        // Each direction may also use part of the board metadata allowance.
        if size_of::<Self>() + size_of_val(rows.as_slice()) + b.sums.len() * size_of::<u16>()
            > 16 * h.combos[p].len() + 256
        {
            return None;
        }
        let wide = width + b.sums.len() >= COMPACT;
        let sums = b
            .sums
            .into_iter()
            // The right operand is always an original reach slot, numbered
            // 1–128. Wide steps store it zero-based to fit it in seven bits.
            .map(|(a, b)| {
                if wide {
                    a | (u16::from(b - 1) << 9)
                } else {
                    u16::from_le_bytes([a as u8, b])
                }
            })
            .collect();
        Some(Box::new(Self {
            rows: rows.into_boxed_slice(),
            sums,
            mass_sums: mass_sums as u16,
            zero_ties: zero_ties as u8,
            blocked,
        }))
    }

    #[inline]
    fn totals(&self, valid: &[bool], reach: &[f64]) -> (f64, f64) {
        let full = match reach.len() {
            32 => <&[f64; 32]>::try_from(reach).unwrap().iter().sum::<f64>(),
            64 => <&[f64; 64]>::try_from(reach).unwrap().iter().sum::<f64>(),
            128 => <&[f64; 128]>::try_from(reach).unwrap().iter().sum::<f64>(),
            _ => reach.iter().sum::<f64>(),
        };
        // Chance traversal normally zeros board-blocked hands. In that case
        // both thresholds share the same canonical sum. A supplied nonzero
        // blocked weight still affects only the direct-payoff threshold.
        for (word, mut blocked) in self.blocked.into_iter().enumerate() {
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

    // A fold needs only the initial card totals, before any rank prefixes.
    // Use the same compiled slots and cancellation fallback as the showdown.
    pub(super) fn fold<const ADD_TO_CALL: bool>(
        &self,
        h: &Hands,
        p: usize,
        reach: &[f64],
        payoff: f64,
        out: &mut [f64],
        masses: &mut [f64],
    ) {
        if self.is_wide(reach.len()) {
            self.fold_impl::<WIDE, ADD_TO_CALL>(h, p, reach, payoff, out, masses);
        } else {
            self.fold_impl::<COMPACT, ADD_TO_CALL>(h, p, reach, payoff, out, masses);
        }
    }

    fn fold_impl<const SLOTS: usize, const ADD_TO_CALL: bool>(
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
            Self::fill_slots::<SLOTS>(reach, &self.sums[..self.mass_sums as usize], w);
            let small = total * 1e-4;
            for row in &self.rows {
                let i = row.own as usize;
                let [a, b] = row.all;
                let m = total - w[row.slot::<SLOTS>(a, 0)] - w[row.slot::<SLOTS>(b, 1)]
                    + w[row.same as usize];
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
        });
        if !ADD_TO_CALL && masses.iter().any(|&m| m != 0.) {
            for (v, &m) in out.iter_mut().zip(masses.iter()) {
                *v = m * payoff;
            }
        }
    }

    #[inline]
    fn fill_slots<const SLOTS: usize>(reach: &[f64], sums: &[u16], w: &mut [f64; WIDE]) {
        let start = reach.len() + 1;
        w[1..start].copy_from_slice(reach);
        for (k, &sum) in sums.iter().enumerate() {
            let (a, b) = if SLOTS == WIDE {
                (usize::from(sum) & (WIDE - 1), usize::from(sum >> 9) + 1)
            } else {
                let [a, b] = sum.to_le_bytes();
                (usize::from(a), usize::from(b))
            };
            w[start + k] = w[a] + w[b];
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
        if self.is_wide(reach.len()) {
            self.values_impl::<WIDE>(h, p, reach, pay, out, masses);
        } else {
            self.values_impl::<COMPACT>(h, p, reach, pay, out, masses);
        }
    }

    fn values_impl<const SLOTS: usize>(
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
            Self::fill_slots::<SLOTS>(reach, &self.sums, slots);
            let mut sum = 0.0;
            for (cell, hand) in prefix[1..].iter_mut().zip(&h.sorted[q]) {
                sum += slots[hand.id() + 1];
                *cell = sum;
            }
            let (zero_ties, tied) = self.rows.split_at(self.zero_ties as usize);
            Self::showdown_rows::<SLOTS, false>(
                zero_ties, h, p, reach, pay, out, masses, slots, prefix, total, small, mass_small,
            );
            Self::showdown_rows::<SLOTS, true>(
                tied, h, p, reach, pay, out, masses, slots, prefix, total, small, mass_small,
            );
        });
        if masses.iter().all(|&m| m == 0.0) {
            out.fill(0.0);
        }
    }

    fn showdown_rows<const SLOTS: usize, const TIES: bool>(
        rows: &[Row],
        h: &Hands,
        p: usize,
        reach: &[f64],
        pay: [f64; 3],
        out: &mut [f64],
        masses: &mut [f64],
        w: &[f64; WIDE],
        prefix: &[f64; 129],
        total: f64,
        small: f64,
        mass_small: f64,
    ) {
        let win = pay[2] - pay[0];
        let tie = pay[1] - pay[0];
        let empty_tie = 0.0 * tie;
        for row in rows {
            let i = row.own as usize;
            let same = w[row.same as usize];
            let remove = |mass: f64, [a, b]: [u8; 2], bit, same: f64| {
                (mass - w[row.slot::<SLOTS>(a, bit)] - w[row.slot::<SLOTS>(b, bit + 1)] + same)
                    .max(0.0)
            };
            let mut m = remove(total, row.all, 0, same);
            if m <= mass_small {
                m = h.direct_mass(p, i, reach)
            }
            masses[i] = m;
            out[i] = if m > 0.0 && m <= small {
                h.direct_value(p, i, reach, pay)
            } else {
                m * pay[0]
                    + remove(prefix[row.start as usize], row.lower, 2, 0.0) * win
                    + if TIES {
                        remove(w[row.slot::<SLOTS>(row.tie, 6)], row.tied, 4, same) * tie
                    } else {
                        empty_tie
                    }
            };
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
        assert_eq!(hands.indexed[0].as_ref().unwrap().zero_ties, 0);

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
