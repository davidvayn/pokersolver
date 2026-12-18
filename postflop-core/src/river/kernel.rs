//! Exact river strength sweep with inclusion/exclusion card marginals. No dense
//! private-pair matrix and no suit/range symmetry assumption.
use crate::{
    cards::{all_combos, Combo},
    evaluator,
    game::ValidatedGame,
};
use std::{ops::Deref, sync::Arc};

pub(super) struct Support {
    pub combos: [Vec<Combo>; 2],
    masks: [Vec<u64>; 2],
    same: [Vec<Option<usize>>; 2],
}
pub(super) struct Hands {
    support: Arc<Support>,
    board_mask: u64,
    pub valid: [Vec<bool>; 2],
    ranks: [Vec<u32>; 2],
    sorted: [Vec<usize>; 2],
    narrow: [Option<Box<NarrowSweep>>; 2],
}
// With at most two opposing holdings per card, a card marginal is
// at most one addition. Precompute the indices and rank boundaries once
// per board. The sentinel selects a trailing zero in the local reach array.
// No private-pair payoff table or approximate blocker cancellation is used.
const NARROW: usize = 16;
const ABSENT: u8 = NARROW as u8;

#[derive(Clone, Copy, Default)]
struct Blockers {
    high: [u8; 2],
    low: [u8; 2],
    same: u8,
}

impl Blockers {
    #[inline]
    fn remove(self, mass: f64, w: &[f64; NARROW + 1]) -> f64 {
        let card = |[a, b]: [u8; 2]| w[a as usize] + w[b as usize];
        (mass - card(self.high) - card(self.low) + w[self.same as usize]).max(0.0)
    }
}

#[derive(Clone, Copy, Default)]
struct SweepRow {
    all: Blockers,
    lower: Blockers,
    tied: Blockers,
    start: u8,
    end: u8,
}

struct NarrowSweep {
    rows: [SweepRow; NARROW],
}

// Two optional plans share the existing 1 KiB board metadata allowance.
const _: () = assert!(std::mem::size_of::<NarrowSweep>() <= 512);

impl NarrowSweep {
    fn compile(hands: &Hands, p: usize) -> Option<Self> {
        let q = 1 - p;
        if hands.combos.iter().any(|c| c.len() > NARROW) {
            return None;
        }
        let mut index = [[ABSENT; 2]; 52];
        for &j in &hands.sorted[q] {
            for c in hands.combos[q][j].cards() {
                let slots = &mut index[c as usize];
                if slots[1] != ABSENT {
                    return None;
                }
                slots[usize::from(slots[0] != ABSENT)] = j as u8;
            }
        }
        let rows = std::array::from_fn(|i| {
            let Some(c) = hands.combos[p].get(i) else {
                return SweepRow::default();
            };
            let rank = hands.ranks[p][i];
            let high = index[c.high as usize];
            let low = index[c.low as usize];
            let same = hands.same[p][i].map_or(ABSENT, |j| j as u8);
            let filter = |j: u8, order| {
                if j != ABSENT && hands.ranks[q][j as usize].cmp(&rank) == order {
                    j
                } else {
                    ABSENT
                }
            };
            use std::cmp::Ordering::{Equal, Less};
            SweepRow {
                all: Blockers { high, low, same },
                lower: Blockers {
                    high: high.map(|j| filter(j, Less)),
                    low: low.map(|j| filter(j, Less)),
                    same: ABSENT,
                },
                tied: Blockers {
                    high: high.map(|j| filter(j, Equal)),
                    low: low.map(|j| filter(j, Equal)),
                    same,
                },
                start: hands.sorted[q].partition_point(|&j| hands.ranks[q][j] < rank) as u8,
                end: hands.sorted[q].partition_point(|&j| hands.ranks[q][j] <= rank) as u8,
            }
        });
        Some(Self { rows })
    }

    fn values(
        &self,
        hands: &Hands,
        p: usize,
        reach: &[f64],
        payoffs: [f64; 3],
        showdown: bool,
        out: &mut [f64],
        masses: &mut [f64],
    ) {
        let q = 1 - p;
        let mut w = [0.0; NARROW + 1];
        let mut total = 0.0;
        for (j, &weight) in reach.iter().enumerate() {
            if hands.valid[q][j] {
                w[j] = weight;
                total += weight;
            }
        }
        if total == 0.0 {
            return;
        }
        let compatible = |i: usize| {
            let blocked = hands.masks[p][i] | hands.board_mask;
            reach
                .iter()
                .enumerate()
                .filter(move |(j, _)| hands.masks[q][*j] & blocked == 0)
        };
        masses.fill(0.0);
        for &i in &hands.sorted[p] {
            let m = self.rows[i].all.remove(total, &w);
            masses[i] = if m <= total * 1e-4 {
                compatible(i).map(|(_, w)| *w).sum()
            } else {
                m
            };
        }
        if masses.iter().all(|m| *m == 0.0) {
            return;
        }
        if !showdown {
            for (v, &m) in out.iter_mut().zip(masses.iter()) {
                *v = m * payoffs[0];
            }
            return;
        }
        // The generic sweep adds lower ranks in strength order. Ties
        // start at zero for each group, so never subtract two prefixes.
        let mut prefix = [0.0; NARROW + 1];
        for (k, &j) in hands.sorted[q].iter().enumerate() {
            prefix[k + 1] = prefix[k] + w[j];
        }
        let small = reach.iter().sum::<f64>() * 1e-4;
        for &i in &hands.sorted[p] {
            let row = self.rows[i];
            let m = masses[i];
            if m > 0.0 && m <= small {
                out[i] = compatible(i)
                    .map(|(j, w)| {
                        let result = match hands.ranks[p][i].cmp(&hands.ranks[q][j]) {
                            std::cmp::Ordering::Less => 0,
                            std::cmp::Ordering::Equal => 1,
                            std::cmp::Ordering::Greater => 2,
                        };
                        w * payoffs[result]
                    })
                    .sum();
                continue;
            }
            let start = row.start as usize;
            let tied = hands.sorted[q][start..row.end as usize]
                .iter()
                .fold(0.0, |x, &j| x + w[j]);
            out[i] = m * payoffs[0]
                + row.lower.remove(prefix[start], &w) * (payoffs[2] - payoffs[0])
                + row.tied.remove(tied, &w) * (payoffs[1] - payoffs[0]);
        }
    }
}

impl Deref for Hands {
    type Target = Support;
    fn deref(&self) -> &Support {
        &self.support
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn narrow_blockers_match_general_sweep_bit_for_bit() {
        let data: serde_json::Value =
            serde_json::from_str(include_str!("../../../data/postflop/reference-v1.json")).unwrap();
        let mut game: crate::GameSpec =
            serde_json::from_value(data["fixtures"][0]["game"].clone()).unwrap();
        game.board = vec![48, 37, 22];
        // Separate blockers, a shared combo, and rows removed by later cards.
        let holes = [
            [
                (51, 50),
                (24, 25),
                (46, 42),
                (36, 32),
                (20, 21),
                (49, 13),
                (30, 26),
                (40, 28),
            ],
            [
                (51, 47),
                (46, 45),
                (42, 38),
                (39, 35),
                (49, 36),
                (30, 27),
                (24, 20),
                (40, 28),
            ],
        ];
        game.ranges = holes.map(|seat| {
            seat.map(|(a, b)| crate::game::ComboWeight {
                combo_key: Combo::new(a, b).key() as u16,
                weight: 1.0,
            })
            .to_vec()
        });
        let support = Arc::new(Support::new(&game.clone().validate().unwrap()));
        for board in [
            vec![48, 37, 22],
            vec![48, 37, 22, 40],
            vec![48, 37, 22, 2, 0],
            vec![48, 37, 22, 51, 42],
            vec![0, 4, 8, 12, 16],
        ] {
            let mut hands = Hands::new(support.clone(), &board);
            for p in 0..2 {
                assert!(hands.narrow[p].is_some());
                for mask in 0..256 {
                    let reach: [f64; 8] = std::array::from_fn(|j| {
                        if mask & (1 << j) == 0 {
                            0.0
                        } else if j == 2 {
                            1e-30
                        } else {
                            (j + 1) as f64 / 13.0
                        }
                    });
                    for showdown in [false, true] {
                        let pay = [-3.0, 1.0005, 5.0];
                        let fast = hands.values(p, &reach, pay, showdown);
                        let sweep = hands.narrow[p].take();
                        let slow = hands.values(p, &reach, pay, showdown);
                        hands.narrow[p] = sweep;
                        assert!(fast.iter().zip(&slow).all(|(a,b)| a.to_bits()==b.to_bits()),
                            "board={board:?} p={p} reach={reach:?} showdown={showdown} fast={fast:?} slow={slow:?}");
                    }
                }
            }
        }
        game.ranges[1][1].combo_key = Combo::new(51, 45).key() as u16;
        game.ranges[1][2].combo_key = Combo::new(51, 43).key() as u16;
        let support = Arc::new(Support::new(&game.clone().validate().unwrap()));
        assert!(Hands::new(support, &game.board).narrow[0].is_none());
    }

    #[test]
    fn final_fold_call_matches_independent_leaves_with_overlapping_blockers() {
        let data: serde_json::Value =
            serde_json::from_str(include_str!("../../../data/postflop/reference-v1.json")).unwrap();
        let mut game: crate::GameSpec =
            serde_json::from_value(data["fixtures"][0]["game"].clone()).unwrap();
        game.board = vec![48, 37, 22];
        // Each card occurs twice in the ring. Also exercise the general path
        // above the limit and odd widths.
        let deck: Vec<u8> = (0..52).filter(|c| !game.board.contains(c)).collect();
        for width in [15, 16, 32] {
            game.ranges = std::array::from_fn(|p| {
                (0..width)
                    .map(|j| {
                        let a = deck[j];
                        let b = deck[(j + 1 + p) % width];
                        crate::game::ComboWeight {
                            combo_key: Combo::new(a, b).key() as u16,
                            weight: 1.0,
                        }
                    })
                    .collect()
            });
            let support = Arc::new(Support::new(&game.clone().validate().unwrap()));
            let mut hands = Hands::new(support, &[48, 37, 22, 3, 15]);
            for p in 0..2 {
                assert_eq!(hands.narrow[p].is_some(), width <= NARROW);
                for anchor in 0..=width {
                    let reach: Vec<_> = (0..width)
                        .map(|j| {
                            if anchor == width {
                                0.0
                            } else if j == anchor {
                                0.9
                            } else if j % 3 == 0 {
                                1e-30
                            } else {
                                0.0
                            }
                        })
                        .collect();
                    let mut scratch = vec![f64::NAN; width];
                    for (fold_value, pay) in [
                        (-1.0, [-3.0, 1.0005, 5.0]),
                        (0.0, [-1.0, 0.0, 1.0]),
                        (1.0, [0.0; 3]),
                    ] {
                        let mut fold = vec![f64::NAN; width];
                        let mut call = fold.clone();
                        hands.fold_call_into(
                            p,
                            &reach,
                            fold_value,
                            pay,
                            &mut fold,
                            &mut call,
                            &mut scratch,
                        );
                        let sweep = hands.narrow[p].take();
                        for (actual, expected) in [
                            (fold, hands.values(p, &reach, [fold_value; 3], false)),
                            (call, hands.values(p, &reach, pay, true)),
                        ] {
                            assert!(
                                actual
                                    .iter()
                                    .zip(expected)
                                    .all(|(a, b)| a.to_bits() == b.to_bits()),
                                "width={width} p={p} anchor={anchor}"
                            );
                        }
                        hands.narrow[p] = sweep;
                    }
                }
            }
        }
    }

    #[test]
    fn cancellation_masses_preserve_structural_zeros_and_tiny_positive_support_bitwise() {
        let fixtures: serde_json::Value =
            serde_json::from_str(include_str!("../../../data/postflop/reference-v1.json")).unwrap();
        let mut spec: crate::GameSpec =
            serde_json::from_value(fixtures["fixtures"][0]["game"].clone()).unwrap();
        spec.board = vec![0, 5, 10, 23];
        for range in &mut spec.ranges {
            *range = all_combos()
                .iter()
                .map(|c| crate::game::ComboWeight {
                    combo_key: c.key() as u16,
                    weight: 1.0,
                })
                .collect();
        }
        let game = spec.validate().unwrap();
        let hands = Hands::new(Arc::new(Support::new(&game)), &[0, 5, 10, 23, 28]);
        for p in 0..2 {
            let live: Vec<_> = (0..hands.combos[1 - p].len())
                .filter(|&i| hands.valid[1 - p][i])
                .collect();
            for mode in 0..5 {
                let mut reach = vec![0.0; hands.combos[1 - p].len()];
                if mode == 4 {
                    reach.fill(-0.0);
                }
                if mode > 0 {
                    reach[live[0]] = 0.7;
                }
                if mode == 2 {
                    reach[*live.last().unwrap()] = 1e-300;
                }
                if mode == 3 {
                    for (i, w) in reach.iter_mut().enumerate() {
                        *w = (i % 17) as f64 / 23.0;
                    }
                }
                let actual = hands.masses(p, &reach);
                let mut total = Marginal::zero();
                for (i, (&c, &w)) in hands.combos[1 - p].iter().zip(&reach).enumerate() {
                    if hands.valid[1 - p][i] {
                        total.add(c, w);
                    }
                }
                for (i, &c) in hands.combos[p].iter().enumerate() {
                    // Original cancellation-protected summation, not the new
                    // support-count implementation. Keep its arithmetic order.
                    let expected = if !hands.valid[p][i] || total.total == 0.0 {
                        0.0
                    } else {
                        let mass = total.compatible(c, hands.same[p][i].map_or(0.0, |j| reach[j]));
                        if mass <= total.total * 1e-4 {
                            hands.combos[1 - p]
                                .iter()
                                .enumerate()
                                .filter(|(j, other)| hands.valid[1 - p][*j] && !c.overlaps(**other))
                                .map(|(j, _)| reach[j])
                                .sum()
                        } else {
                            mass
                        }
                    };
                    assert_eq!(
                        actual[i].to_bits(),
                        expected.to_bits(),
                        "seat {p}, mode {mode}, row {i}"
                    );
                }
                if mode == 2 {
                    assert!(actual.iter().any(|&m| m == 1e-300));
                }
            }
        }
    }
    #[test]
    fn full_range_strength_sweep_matches_every_compatible_pair() {
        let fixtures: serde_json::Value =
            serde_json::from_str(include_str!("../../../data/postflop/reference-v1.json")).unwrap();
        let mut spec: crate::GameSpec =
            serde_json::from_value(fixtures["fixtures"][0]["game"].clone()).unwrap();
        for range in &mut spec.ranges {
            *range = all_combos()
                .iter()
                .map(|c| crate::game::ComboWeight {
                    combo_key: c.key() as u16,
                    weight: 1.0,
                })
                .collect();
        }
        let game = spec.validate().unwrap();
        let hands = Hands::new(Arc::new(Support::new(&game)), &game.spec.board);
        for p in 0..2 {
            let reach: Vec<_> = (0..hands.combos[1 - p].len())
                .map(|i| (i * 7 % 13) as f64 / 17.0)
                .collect();
            let fast = hands.values(p, &reach, [-2.0, 3.0, 7.0], true);
            for (i, c) in hands.combos[p].iter().enumerate() {
                let exact: f64 = hands.combos[1 - p]
                    .iter()
                    .enumerate()
                    .filter(|(_, other)| !c.overlaps(**other))
                    .map(|(j, _)| {
                        reach[j]
                            * match hands.ranks[p][i].cmp(&hands.ranks[1 - p][j]) {
                                std::cmp::Ordering::Less => -2.0,
                                std::cmp::Ordering::Equal => 3.0,
                                std::cmp::Ordering::Greater => 7.0,
                            }
                    })
                    .sum();
                assert!(
                    (fast[i] - exact).abs() < 1e-8,
                    "{p}:{i}: {} != {exact}",
                    fast[i]
                );
            }
        }
    }
    #[test]
    fn reused_outputs_and_sparse_tie_reset_match_direct_pairs() {
        let fixtures: serde_json::Value =
            serde_json::from_str(include_str!("../../../data/postflop/reference-v1.json")).unwrap();
        let mut spec: crate::GameSpec =
            serde_json::from_value(fixtures["fixtures"][0]["game"].clone()).unwrap();
        for board in [[32, 36, 40, 44, 48], [0, 1, 2, 16, 48], [0, 5, 10, 23, 28]] {
            spec.board = board.to_vec();
            for (p, range) in spec.ranges.iter_mut().enumerate() {
                *range = all_combos()
                    .iter()
                    .enumerate()
                    .filter(|(i, _)| (i + p) % 3 == 0)
                    .map(|(_, c)| crate::game::ComboWeight {
                        combo_key: c.key() as u16,
                        weight: 1.0,
                    })
                    .collect();
            }
            let game = spec.clone().validate().unwrap();
            let hands = Hands::new(Arc::new(Support::new(&game)), &board);
            for p in 0..2 {
                let mut out = vec![f64::NAN; hands.combos[p].len()];
                let mut masses = out.clone();
                for mode in [0, 1, 2, 0] {
                    let reach: Vec<_> = (0..hands.combos[1 - p].len())
                        .map(|i| {
                            if mode == 1 || i % 5 == 0 || (mode == 2 && i % 97 != 1) {
                                0.0
                            } else {
                                (i % 17) as f64 / 23.0
                            }
                        })
                        .collect();
                    for showdown in [true, false] {
                        hands.values_into(
                            p,
                            &reach,
                            [-3.0, 2.0, 7.0],
                            showdown,
                            &mut out,
                            &mut masses,
                        );
                        for (i, &c) in hands.combos[p].iter().enumerate() {
                            let exact: f64 = if hands.valid[p][i] {
                                hands.combos[1 - p]
                                    .iter()
                                    .enumerate()
                                    .filter(|(j, other)| {
                                        hands.valid[1 - p][*j] && !c.overlaps(**other)
                                    })
                                    .map(|(j, _)| {
                                        reach[j]
                                            * if !showdown {
                                                -3.0
                                            } else {
                                                match hands.ranks[p][i].cmp(&hands.ranks[1 - p][j])
                                                {
                                                    std::cmp::Ordering::Less => -3.0,
                                                    std::cmp::Ordering::Equal => 2.0,
                                                    std::cmp::Ordering::Greater => 7.0,
                                                }
                                            }
                                    })
                                    .sum()
                            } else {
                                0.0
                            };
                            assert!(
                                (out[i] - exact).abs() < 1e-9,
                                "{board:?}:{p}:{i}: {} != {exact}",
                                out[i]
                            );
                        }
                    }
                }
            }
        }
    }
}
#[derive(Clone)]
struct Marginal {
    total: f64,
    cards: [f64; 52],
}
impl Marginal {
    fn zero() -> Self {
        Self {
            total: 0.0,
            cards: [0.0; 52],
        }
    }
    fn add(&mut self, c: Combo, w: f64) {
        self.total += w;
        self.cards[c.high as usize] += w;
        self.cards[c.low as usize] += w;
    }
    fn compatible(&self, c: Combo, same: f64) -> f64 {
        // Roundoff can leave a few ulps below zero after cancelling blockers.
        (self.total - self.cards[c.high as usize] - self.cards[c.low as usize] + same).max(0.0)
    }
}

// Integer support counts prove a cancellation result is exactly zero. They do
// not threshold small weights. Built lazily only for cancellation-sensitive
// calls; ordinary dense masses pay no counting/heap-allocation cost.
struct CardCounts {
    total: u16,
    cards: [u16; 52],
}
impl CardCounts {
    fn zero() -> Self {
        Self {
            total: 0,
            cards: [0; 52],
        }
    }
    fn add(&mut self, c: Combo) {
        self.total += 1;
        self.cards[c.high as usize] += 1;
        self.cards[c.low as usize] += 1;
    }
    fn compatible(&self, c: Combo, same: bool) -> u16 {
        // At most 1326 rows. Add the double-counted identical hand before
        // subtracting the two card counts, so intermediate values cannot wrap.
        self.total + u16::from(same) - self.cards[c.high as usize] - self.cards[c.low as usize]
    }
}
struct ExactZeros {
    positive: CardCounts,
    positive_zero: CardCounts,
    nonnegative: bool,
}
impl ExactZeros {
    fn new(combos: &[Combo], valid: &[bool], reach: &[f64]) -> Self {
        let mut s = Self {
            positive: CardCounts::zero(),
            positive_zero: CardCounts::zero(),
            nonnegative: true,
        };
        for (i, (&c, &w)) in combos.iter().zip(reach).enumerate() {
            if !valid[i] {
                continue;
            }
            if w > 0.0 {
                s.positive.add(c);
            } else if w.to_bits() == 0 {
                s.positive_zero.add(c);
            } else if w != 0.0 {
                s.nonnegative = false;
            }
        }
        s
    }
    fn mass(&self, c: Combo, same_weight: Option<f64>) -> Option<f64> {
        if !self.nonnegative
            || self
                .positive
                .compatible(c, same_weight.is_some_and(|w| w > 0.0))
                > 0
        {
            return None;
        }
        // Preserve the original sum's signed zero, including an empty compatible
        // set or one containing only -0.0. This matters to bitwise audit parity.
        Some(
            if self
                .positive_zero
                .compatible(c, same_weight.is_some_and(|w| w.to_bits() == 0))
                > 0
            {
                0.0
            } else {
                -0.0
            },
        )
    }
}
impl Support {
    pub fn new(game: &ValidatedGame) -> Self {
        let all = all_combos();
        let combos: [Vec<Combo>; 2] = std::array::from_fn(|p| {
            game.spec.ranges[p]
                .iter()
                .map(|r| all[r.combo_key as usize])
                .collect()
        });
        let same = std::array::from_fn(|p| {
            let mut lookup = [None; 1326];
            for (i, c) in combos[1 - p].iter().enumerate() {
                lookup[c.key()] = Some(i);
            }
            combos[p].iter().map(|c| lookup[c.key()]).collect()
        });
        let masks = std::array::from_fn(|p| {
            combos[p]
                .iter()
                .map(|c| (1u64 << c.high) | (1u64 << c.low))
                .collect()
        });
        Self {
            combos,
            masks,
            same,
        }
    }
}
impl Hands {
    pub fn new(support: Arc<Support>, board: &[u8]) -> Self {
        let combos = &support.combos;
        let valid: [Vec<bool>; 2] = std::array::from_fn(|p| {
            combos[p]
                .iter()
                .map(|c| !board.contains(&c.high) && !board.contains(&c.low))
                .collect()
        });
        let ranks: [Vec<u32>; 2] = std::array::from_fn(|p| {
            combos[p]
                .iter()
                .enumerate()
                .map(|(i, c)| {
                    if board.len() != 5 || !valid[p][i] {
                        return 0;
                    }
                    let mut cards = board.to_vec();
                    cards.extend(c.cards());
                    evaluator::evaluate(&cards)
                })
                .collect()
        });
        let sorted = std::array::from_fn(|p| {
            let mut v: Vec<_> = (0..combos[p].len()).filter(|&i| valid[p][i]).collect();
            v.sort_by_key(|&i| ranks[p][i]);
            v
        });
        let mut hands = Self {
            narrow: [None, None],
            support,
            board_mask: board.iter().fold(0, |mask, &card| mask | (1u64 << card)),
            valid,
            ranks,
            sorted,
        };
        hands.narrow = std::array::from_fn(|p| NarrowSweep::compile(&hands, p).map(Box::new));
        hands
    }
    pub fn masses(&self, player: usize, reach: &[f64]) -> Vec<f64> {
        let mut out = vec![0.0; self.combos[player].len()];
        self.masses_into(player, reach, &mut out);
        out
    }
    fn masses_into(&self, player: usize, reach: &[f64], out: &mut [f64]) {
        let mut total = Marginal::zero();
        for (i, (&c, &w)) in self.combos[1 - player].iter().zip(reach).enumerate() {
            if self.valid[1 - player][i] {
                total.add(c, w);
            }
        }
        if total.total == 0.0 {
            out.fill(0.0);
            return;
        }
        let mut support = None;
        for (i, &c) in self.combos[player].iter().enumerate() {
            out[i] = if self.valid[player][i] {
                let mass = total.compatible(c, self.same[player][i].map_or(0.0, |j| reach[j]));
                // Near-total blocker cancellation must not create a phantom
                // posterior or amplify ulps into conditional action EVs.
                if mass <= total.total * 1e-4 {
                    let blocked = self.masks[player][i] | self.board_mask;
                    let counts = support.get_or_insert_with(|| {
                        ExactZeros::new(&self.combos[1 - player], &self.valid[1 - player], reach)
                    });
                    counts
                        .mass(c, self.same[player][i].map(|j| reach[j]))
                        .unwrap_or_else(|| {
                            self.combos[1 - player]
                                .iter()
                                .enumerate()
                                .filter(|(j, _)| self.masks[1 - player][*j] & blocked == 0)
                                .map(|(j, _)| reach[j])
                                .sum()
                        })
                } else {
                    mass
                }
            } else {
                0.0
            };
        }
    }
    /// Payoffs are [loss,tie,win], already in root-incremental bb.
    #[cfg(test)]
    pub fn values(
        &self,
        player: usize,
        reach: &[f64],
        payoffs: [f64; 3],
        showdown: bool,
    ) -> Vec<f64> {
        let mut out = vec![0.0; self.combos[player].len()];
        let mut masses = vec![0.0; out.len()];
        self.values_into(player, reach, payoffs, showdown, &mut out, &mut masses);
        out
    }
    /// Fold and call share the opponent's reach at a final own decision.
    /// Both showdown sweeps write the exact compatible mass of each hand.
    /// Clear scratch first because a zero-reach leaf can return early.
    pub(super) fn fold_call_into(
        &self,
        player: usize,
        reach: &[f64],
        fold_value: f64,
        showdown: [f64; 3],
        fold: &mut [f64],
        call: &mut [f64],
        masses: &mut [f64],
    ) {
        masses.fill(0.0);
        self.values_into(player, reach, showdown, true, call, masses);
        if showdown.iter().all(|&v| v == 0.0) {
            self.values_into(player, reach, [fold_value; 3], false, fold, masses);
        } else if fold_value == 0.0 || masses.iter().all(|&m| m == 0.0) {
            fold.fill(0.0);
        } else {
            for (v, &m) in fold.iter_mut().zip(masses.iter()) {
                *v = m * fold_value;
            }
        }
    }

    pub fn values_into(
        &self,
        player: usize,
        reach: &[f64],
        payoffs: [f64; 3],
        showdown: bool,
        out: &mut [f64],
        masses: &mut [f64],
    ) {
        out.fill(0.0);
        if reach.iter().all(|w| *w == 0.0) || payoffs.iter().all(|v| *v == 0.0) {
            return;
        }
        if let Some(sweep) = &self.narrow[player] {
            sweep.values(self, player, reach, payoffs, showdown, out, masses);
            return;
        }
        self.masses_into(player, reach, masses);
        if masses.iter().all(|m| *m == 0.0) {
            return;
        }
        if !showdown {
            for (v, &m) in out.iter_mut().zip(masses.iter()) {
                *v = m * payoffs[0];
            }
            return;
        }
        let q = 1 - player;
        let total: f64 = reach.iter().sum();
        let mut lower = Marginal::zero();
        let mut tie = Marginal::zero();
        let mut previous_ties = 0..0;
        let mut cursor = 0;
        let mut k = 0;
        while k < self.sorted[player].len() {
            let rank = self.ranks[player][self.sorted[player][k]];
            while cursor < self.sorted[q].len() && self.ranks[q][self.sorted[q][cursor]] < rank {
                let j = self.sorted[q][cursor];
                lower.add(self.combos[q][j], reach[j]);
                cursor += 1;
            }
            // Reset only cards touched by the preceding tied rank. Clearing a
            // 52-card marginal for every own rank dominated narrow-range leaves.
            // Each new group still adds weights in exactly the original order.
            tie.total = 0.0;
            for at in previous_ties.clone() {
                let c = self.combos[q][self.sorted[q][at]];
                tie.cards[c.high as usize] = 0.0;
                tie.cards[c.low as usize] = 0.0;
            }
            let mut end = cursor;
            while end < self.sorted[q].len() && self.ranks[q][self.sorted[q][end]] == rank {
                let j = self.sorted[q][end];
                tie.add(self.combos[q][j], reach[j]);
                end += 1;
            }
            previous_ties = cursor..end;
            while k < self.sorted[player].len()
                && self.ranks[player][self.sorted[player][k]] == rank
            {
                let i = self.sorted[player][k];
                let c = self.combos[player][i];
                // Identical holdings always tie, and require the +same correction.
                let same = self.same[player][i].map_or(0.0, |j| reach[j]);
                out[i] = masses[i] * payoffs[0]
                    + lower.compatible(c, 0.0) * (payoffs[2] - payoffs[0])
                    + tie.compatible(c, same) * (payoffs[1] - payoffs[0]);
                k += 1;
            }
        }
        for i in 0..self.combos[player].len() {
            if self.valid[player][i] && masses[i] > 0.0 && masses[i] <= total * 1e-4 {
                let blocked = self.masks[player][i] | self.board_mask;
                out[i] = self.combos[q]
                    .iter()
                    .enumerate()
                    .filter(|(j, _)| self.masks[q][*j] & blocked == 0)
                    .map(|(j, _)| {
                        reach[j]
                            * payoffs[match self.ranks[player][i].cmp(&self.ranks[q][j]) {
                                std::cmp::Ordering::Less => 0,
                                std::cmp::Ordering::Equal => 1,
                                std::cmp::Ordering::Greater => 2,
                            }]
                    })
                    .sum();
            }
        }
    }
}
