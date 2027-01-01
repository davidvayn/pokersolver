//! Exact river strength sweep with inclusion/exclusion card marginals. No dense
//! private-pair matrix and no suit/range symmetry assumption.
use crate::{
    cards::{all_combos, Combo},
    evaluator,
    game::ValidatedGame,
};
use std::{ops::Deref, sync::Arc};

mod indexed;
pub(super) use indexed::{batch_scratch_bytes, full_index_bytes, BATCH_INDEX_RESERVE};

// Four f32 reach lanes and one exact check share the same compiled board plan.
pub(super) const MAX_BATCH_HANDS: usize = indexed::MAX_HANDS;
pub(super) const MAX_FULL_BATCH_HANDS: usize = indexed::FULL_HANDS;
pub(super) struct RiverBatch<'a> {
    pub player: usize,
    // Our two responses to an opposing wager, then their two calls.
    pub reaches: [&'a [f64]; 4],
    pub fold_reaches: [&'a [f64]; 2],
    pub showdown: [[f64; 3]; 4],
    pub fold_pay: [f64; 2],
    pub check_reach: &'a [f64],
    pub check_showdown: [f64; 3],
    pub check_value: &'a mut [f64],
    pub check_mass: &'a mut [f64],
    pub root_is_ours: bool,
    pub values: [&'a mut [f64]; 4],
    pub response_mass: [&'a mut [f64]; 2],
}

pub(super) struct Support {
    pub combos: [Vec<Combo>; 2],
    pub(super) extra_index_bytes_per_hand: usize,
    pub(super) batched: bool,
    pub(super) full_index: bool,
    flop_root: bool,
    masks: [Vec<u64>; 2],
    max_blocked: [usize; 2],
    same: [Vec<Option<usize>>; 2],
    same_order: bool,
    high_ends: [[u16; 52]; 2],
}
pub(super) struct Hands {
    support: Arc<Support>,
    board_mask: u64,
    pub valid: [Box<[bool]>; 2],
    ranks: [Box<[u32]>; 2],
    sorted: [Box<[Ranked]>; 2],
    groups: [Box<[Group]>; 2],
    indexed: [Option<Box<indexed::Indexed>>; 2],
    narrow: [Option<Box<NarrowSweep>>; 2],
}
// A full deck has only 1326 private combinations. Equal ranks stay in
// canonical order so both marginal and tie additions are reproducible.
#[derive(Clone, Copy)]
struct Ranked {
    index: u16,
    combo: Combo,
}
impl Ranked {
    fn id(self) -> usize {
        self.index as usize
    }
}
struct Group {
    own_end: u16,
    lower_end: u16,
    tie_end: u16,
}

struct RiverRanks<'a> {
    board: &'a [u8; 5],
    flush: Option<(u8, u32)>,
    scores: [[u32; 4]; 13 * 14 / 2],
}

impl<'a> RiverRanks<'a> {
    fn new(board: &'a [u8; 5]) -> Self {
        let mut suits = [0u32; 4];
        for &card in board {
            suits[(card & 3) as usize] += 1;
        }
        // With two private cards, only a suit already present at least
        // three times on the board can change the hand rank.
        let flush = suits
            .into_iter()
            .enumerate()
            .find(|&(_, count)| count >= 3)
            .map(|(suit, count)| (suit as u8, 5 - count));
        Self {
            board,
            flush,
            scores: [[0; 4]; 13 * 14 / 2],
        }
    }

    fn score(&mut self, combo: Combo) -> u32 {
        let high = (combo.high >> 2) as usize;
        let low = (combo.low >> 2) as usize;
        let mut flush = self.flush.map_or(0, |(suit, needed)| {
            let membership =
                u8::from(combo.high & 3 == suit) | (u8::from(combo.low & 3 == suit) << 1);
            if membership.count_ones() >= needed {
                membership as usize
            } else {
                0
            }
        });
        // For a pocket pair a matching suit contributes the same rank
        // whichever card has it. Other hands need both membership flags.
        if high == low && flush == 2 {
            flush = 1;
        }
        let cell = &mut self.scores[high * (high + 1) / 2 + low][flush];
        if *cell == 0 {
            let [a, b, c, d, e] = *self.board;
            *cell = evaluator::evaluate(&[a, b, c, d, e, combo.high, combo.low]) + 1;
        }
        *cell - 1
    }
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
const _: () = {
    assert!(size_of::<NarrowSweep>() <= 512);
    assert!(size_of::<bool>() + size_of::<u32>() + size_of::<Ranked>() + size_of::<Group>() <= 16);
};

impl NarrowSweep {
    fn compile(hands: &Hands, p: usize) -> Option<Self> {
        let q = 1 - p;
        if hands.combos.iter().any(|c| c.len() > NARROW) {
            return None;
        }
        let mut index = [[ABSENT; 2]; 52];
        for hand in &hands.sorted[q] {
            let j = hand.id();
            for c in hand.combo.cards() {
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
                start: hands.sorted[q].partition_point(|h| hands.ranks[q][h.id()] < rank) as u8,
                end: hands.sorted[q].partition_point(|h| hands.ranks[q][h.id()] <= rank) as u8,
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
        masses.fill(0.0);
        for hand in &hands.sorted[p] {
            let i = hand.id();
            let m = self.rows[i].all.remove(total, &w);
            masses[i] = if m <= total * 1e-4 {
                hands.direct_mass(p, i, reach)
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
        for (k, hand) in hands.sorted[q].iter().enumerate() {
            let j = hand.id();
            prefix[k + 1] = prefix[k] + w[j];
        }
        let small = reach.iter().sum::<f64>() * 1e-4;
        for hand in &hands.sorted[p] {
            let i = hand.id();
            let row = self.rows[i];
            let m = masses[i];
            if m > 0.0 && m <= small {
                out[i] = hands.direct_value(p, i, reach, payoffs);
                continue;
            }
            let start = row.start as usize;
            let tied = hands.sorted[q][start..row.end as usize]
                .iter()
                .fold(0.0, |x, h| x + w[h.id()]);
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
    fn cached_river_ranks_match_independent_evaluation_for_every_legal_combo() {
        for board in [
            [0, 5, 10, 15, 20],
            [0, 4, 8, 17, 22],
            [0, 4, 8, 12, 21],
            [0, 4, 8, 12, 16],
            [0, 1, 4, 5, 8],
        ] {
            let mut cached = RiverRanks::new(&board);
            let [a, b, c, d, e] = board;
            for combo in all_combos() {
                let [high, low] = combo.cards();
                if !board.contains(&high) && !board.contains(&low) {
                    assert_eq!(
                        cached.score(combo),
                        evaluator::evaluate(&[a, b, c, d, e, high, low]),
                        "board={board:?} combo={combo:?}"
                    );
                }
            }
            let evaluations = cached.scores.iter().flatten().filter(|&&s| s != 0).count();
            assert!(evaluations <= 244, "board={board:?} scores={evaluations}");
        }
    }

    #[test]
    fn combined_fold_and_call_match_separate_terminal_values() {
        for (n, m) in [(17, 13), (64, 63), (128, 128), (129, 130), (256, 256)] {
            let h = Hands::new(bench::support(n, m), &[48, 37, 22, 3, 15]);
            for p in 0..2 {
                let w = h.combos[p].len();
                let other = h.combos[1 - p].len();
                for mode in 0..5 {
                    let fold: Vec<_> = (0..other)
                        .map(|i| match mode {
                            0 => 0.0,
                            1 if i == 0 => 1.0,
                            1 => 1e-25,
                            2 => -0.0,
                            _ => ((i * 7) % 19) as f64 / 19.0,
                        })
                        .collect();
                    let call: Vec<_> = (0..other)
                        .map(|i| match mode {
                            2 => f64::from_bits(1),
                            3 => 0.0,
                            4 if i == 1 => 0.5,
                            4 => 0.0,
                            _ => ((i * 5) % 17) as f64 / 17.0,
                        })
                        .collect();
                    for payoff in [-4., 0., 3.] {
                        let pay = [-2.3, 0.0, 6.11];
                        let a = h.values(p, &fold, [payoff; 3], false);
                        let b = h.values(p, &call, pay, true);
                        let mut v = vec![f64::NAN; w];
                        let mut child = v.clone();
                        let mut masses = v.clone();
                        h.response_into(
                            p,
                            &fold,
                            &call,
                            [payoff; 3],
                            pay,
                            &mut v,
                            &mut child,
                            &mut masses,
                        );
                        for i in 0..w {
                            assert_eq!(
                                v[i].to_bits(),
                                ((0.0 + a[i]) + b[i]).to_bits(),
                                "{n}/{m} p={p} mode={mode} i={i}"
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn paired_values_match_separate_terminal_values_bitwise() {
        for width in [64, 128, 256] {
            let hands = Hands::new(bench::support(width, width), &[48, 37, 22, 3, 15]);
            for player in 0..2 {
                let q = 1 - player;
                let live = hands.sorted[q][0].id();
                let left: Vec<_> = (0..width)
                    .map(|j| ((j * 17 + 5) % 31) as f64 / 31.0)
                    .collect();
                for mode in 0..5 {
                    let right: Vec<_> = (0..width)
                        .map(|j| match mode {
                            0 if hands.valid[q][j] => ((j * 11 + 7) % 23) as f64 / 23.0,
                            1 if !hands.valid[q][j] => 0.9,
                            1 if j == live => 1e-12,
                            2 if j == live => 0.75,
                            3 if j % 11 == 2 => f64::from_bits(1),
                            _ => 0.0,
                        })
                        .collect();
                    let reach = [&left[..], &right[..]];
                    for showdown in [false, true] {
                        let payoffs = [[-3.0, 0.0, 6.11], [-2.0, 0.0, 3.5]];
                        let mut values = [vec![f64::NAN; width], vec![f64::NAN; width]];
                        let mut masses = values.clone();
                        let [a, b] = &mut values;
                        let [am, bm] = &mut masses;
                        hands.values_pair_into(player, reach, payoffs, showdown, [a, b], [am, bm]);
                        for lane in 0..2 {
                            let mut expected = vec![f64::NAN; width];
                            let mut expected_masses = expected.clone();
                            hands.values_into(
                                player,
                                reach[lane],
                                payoffs[lane],
                                showdown,
                                &mut expected,
                                &mut expected_masses,
                            );
                            assert!(
                                values[lane]
                                    .iter()
                                    .zip(expected)
                                    .all(|(a, b)| a.to_bits() == b.to_bits()),
                                "width={width} player={player} mode={mode} lane={lane} showdown={showdown}"
                            );
                            assert!(
                                masses[lane]
                                    .iter()
                                    .zip(expected_masses)
                                    .all(|(a, b)| a.to_bits() == b.to_bits()),
                                "width={width} player={player} mode={mode} lane={lane} showdown={showdown}"
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn wide_showdowns_match_the_marginal_sweep_bit_for_bit() {
        // Exercise both directions, card removal, repeated blockers, identical
        // holdings, board ties, slot overflow and asymmetric supports.
        for (width, other) in [
            (32, 32),
            (47, 63),
            (64, 64),
            (96, 96),
            (128, 33),
            (128, 128),
            (129, 129),
            (256, 256),
            (512, 512),
        ] {
            let support = bench::support(width, other);
            let mut wide_plan_directions = 0;
            for board in [[48, 37, 22, 3, 15], [48, 37, 22, 49, 50], [0, 4, 8, 12, 16]] {
                let hands = Hands::new(support.clone(), &board);
                for p in 0..2 {
                    let q = 1 - p;
                    let n = hands.combos[q].len();
                    if width == 32 {
                        assert!(hands.indexed[p].is_some());
                    }
                    if n > indexed::MAX_HANDS {
                        assert!(hands.indexed[p].is_none());
                    }
                    if n == width
                        && hands.indexed[p]
                            .as_deref()
                            .is_some_and(indexed::Indexed::is_wide)
                    {
                        wide_plan_directions += 1;
                    }
                    let live = hands.sorted[q][0].id();
                    for mode in 0..7 {
                        let mut reach: Vec<_> = (0..n)
                            .map(|j| match mode {
                                0 => ((j * 17 + 5) % 31) as f64 / 31.0,
                                1 if j % 11 == 2 => 0.15,
                                2 => 1e-300,
                                3 => -0.0,
                                4 if !hands.valid[q][j] => 1.0,
                                5 if j == live => f64::from_bits(1),
                                _ => 0.0,
                            })
                            .collect();
                        if mode != 5 {
                            reach[live] = if mode == 4 { 1e-12 } else { 0.7 };
                        }
                        for pay in [[-2.3, 0.0, 6.11], [-0.0, 0.25, 1.0], [3.5, -1.0, 0.0]] {
                            for showdown in [true, false] {
                                let mut expected = vec![0.; hands.combos[p].len()];
                                let mut masses = expected.clone();
                                let mut got = vec![f64::NAN; expected.len()];
                                let mut scratch = got.clone();
                                hands.sweep(p, &reach, pay, showdown, &mut expected, &mut masses);
                                hands.values_into(p, &reach, pay, showdown, &mut got, &mut scratch);
                                for (actual, reference) in [(got, expected), (scratch, masses)] {
                                    for (i, (a, b)) in actual.iter().zip(reference).enumerate() {
                                        assert_eq!(a.to_bits(),b.to_bits(),"{board:?} {width}/{other} p={p} mode={mode} i={i} pay={pay:?} {a} vs {b}");
                                    }
                                }
                            }
                        }
                    }
                }
            }
            if width == other && (width == 128 || width == 256) {
                assert!(wide_plan_directions > 0, "width={width}/{other}");
            }
        }
    }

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
                        let indexed = hands.indexed[p].take();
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
                        hands.indexed[p] = indexed;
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
        let same_order = combos[0] == combos[1];
        let high_ends = std::array::from_fn(|p| {
            let mut end = 0;
            std::array::from_fn(|high| {
                while combos[p].get(end).is_some_and(|c| c.high as usize == high) {
                    end += 1;
                }
                end as u16
            })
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
        // Two private cards can remove at most twice the largest card frequency.
        let max_blocked = std::array::from_fn(|p| {
            let mut counts = [0usize; 52];
            for c in &combos[p] {
                for card in c.cards() {
                    counts[card as usize] += 1;
                }
            }
            2 * counts.into_iter().max().unwrap_or(0)
        });
        Self {
            extra_index_bytes_per_hand: 0,
            batched: false,
            full_index: false,
            flop_root: game.spec.board.len() == 3,
            max_blocked,
            combos,
            masks,
            same,
            same_order,
            high_ends,
        }
    }
}
impl Hands {
    pub(super) fn rank_if_valid(&self, p: usize, row: usize) -> Option<u32> {
        self.valid[p][row].then_some(self.ranks[p][row])
    }

    pub(super) fn rank_groups(
        &self,
        p: usize,
    ) -> impl Iterator<Item = (u32, impl Iterator<Item = usize> + '_)> + '_ {
        let mut start = 0;
        self.groups[p].iter().map(move |group| {
            let end = usize::from(group.own_end);
            let rows = &self.sorted[p][start..end];
            start = end;
            (
                self.ranks[p][rows[0].id()],
                rows.iter().copied().map(Ranked::id),
            )
        })
    }

    pub fn new(support: Arc<Support>, board: &[u8]) -> Self {
        let combos = &support.combos;
        let board_mask = board.iter().fold(0, |mask, &card| mask | (1u64 << card));
        let valid: [Box<[bool]>; 2] = std::array::from_fn(|p| {
            support.masks[p]
                .iter()
                .map(|mask| mask & board_mask == 0)
                .collect()
        });
        let mut river = <&[u8; 5]>::try_from(board).ok().map(RiverRanks::new);
        let ranks: [Box<[u32]>; 2] = std::array::from_fn(|p| {
            let Some(river) = &mut river else {
                return vec![0; combos[p].len()].into_boxed_slice();
            };
            combos[p]
                .iter()
                .zip(&valid[p])
                .map(|(&combo, &valid)| if valid { river.score(combo) } else { 0 })
                .collect()
        });
        let sorted: [Box<[Ranked]>; 2] = std::array::from_fn(|p| {
            let mut v: Vec<_> = (0..combos[p].len())
                .filter(|&i| valid[p][i])
                .map(|i| Ranked {
                    index: i as u16,
                    combo: combos[p][i],
                })
                .collect();
            v.sort_by_key(|h| ranks[p][h.id()]);
            v.into_boxed_slice()
        });
        let groups = std::array::from_fn(|p| {
            let q = 1 - p;
            let mut result = Vec::new();
            let (mut end, mut cursor) = (0, 0);
            while end < sorted[p].len() {
                let rank = ranks[p][sorted[p][end].id()];
                while end < sorted[p].len() && ranks[p][sorted[p][end].id()] == rank {
                    end += 1;
                }
                while cursor < sorted[q].len() && ranks[q][sorted[q][cursor].id()] < rank {
                    cursor += 1;
                }
                let lower_end = cursor as u16;
                while cursor < sorted[q].len() && ranks[q][sorted[q][cursor].id()] == rank {
                    cursor += 1;
                }
                result.push(Group {
                    own_end: end as u16,
                    lower_end,
                    tie_end: cursor as u16,
                });
            }
            result.into_boxed_slice()
        });
        let mut hands = Self {
            narrow: [None, None],
            indexed: [None, None],
            support,
            board_mask,
            valid,
            ranks,
            sorted,
            groups,
        };
        hands.narrow = std::array::from_fn(|p| NarrowSweep::compile(&hands, p).map(Box::new));
        if board.len() == 5 {
            hands.indexed = std::array::from_fn(|p| indexed::Indexed::compile(&hands, p));
        }
        hands
    }
    #[cold]
    fn direct_mass(&self, player: usize, i: usize, reach: &[f64]) -> f64 {
        let blocked = self.masks[player][i] | self.board_mask;
        reach
            .iter()
            .enumerate()
            .filter(|(j, _)| self.masks[1 - player][*j] & blocked == 0)
            .map(|(_, w)| *w)
            .sum()
    }

    #[cold]
    fn direct_value(&self, player: usize, i: usize, reach: &[f64], payoffs: [f64; 3]) -> f64 {
        let q = 1 - player;
        let blocked = self.masks[player][i] | self.board_mask;
        reach
            .iter()
            .enumerate()
            .filter(|(j, _)| self.masks[q][*j] & blocked == 0)
            .map(|(j, w)| {
                w * payoffs[match self.ranks[player][i].cmp(&self.ranks[q][j]) {
                    std::cmp::Ordering::Less => 0,
                    std::cmp::Ordering::Equal => 1,
                    std::cmp::Ordering::Greater => 2,
                }]
            })
            .sum()
    }
    pub fn masses(&self, player: usize, reach: &[f64]) -> Vec<f64> {
        let mut out = vec![0.0; self.combos[player].len()];
        self.masses_into(player, reach, &mut out);
        out
    }
    pub(super) fn masses_into(&self, player: usize, reach: &[f64], out: &mut [f64]) {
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
                    let counts = support.get_or_insert_with(|| {
                        ExactZeros::new(&self.combos[1 - player], &self.valid[1 - player], reach)
                    });
                    counts
                        .mass(c, self.same[player][i].map(|j| reach[j]))
                        .unwrap_or_else(|| self.direct_mass(player, i, reach))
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
    /// All showdown paths write the exact compatible mass of each hand.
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

    // The opponent splits reach between two leaves. After pricing the
    // call, an indexed fold can add its value directly in the same pass
    // that computes blocker-adjusted masses. Keep the original sum order.
    pub(super) fn response_into(
        &self,
        player: usize,
        fold: &[f64],
        call: &[f64],
        fold_pay: [f64; 3],
        call_pay: [f64; 3],
        out: &mut [f64],
        child: &mut [f64],
        masses: &mut [f64],
    ) {
        if let Some(plan) = &self.indexed[player] {
            self.values_into(player, call, call_pay, true, out, masses);
            plan.fold::<true>(self, player, fold, fold_pay[0], out, masses);
        } else {
            self.values_into(player, fold, fold_pay, false, out, masses);
            self.values_into(player, call, call_pay, true, child, masses);
            for (v, &c) in out.iter_mut().zip(child.iter()) {
                *v = (0.0 + *v) + c;
            }
        }
    }

    // With a single live opponent there are only three possible positive-mass
    // outcomes. Keep the sweep's multiply / add order, including rounding.
    fn single(
        &self,
        p: usize,
        j: usize,
        w: f64,
        pay: [f64; 3],
        out: &mut [f64],
        masses: &mut [f64],
    ) {
        let q = 1 - p;
        if !self.valid[q][j] {
            return;
        }
        let blocked = self.masks[q][j] | self.board_mask;
        let rank = self.ranks[q][j];
        let loss = w * pay[0];
        // The +0.0 terms reproduce the final zero tie contribution even
        // when a loss or a rounded win is negative zero.
        let win = loss + w * (pay[2] - pay[0]) + 0.0;
        let tie = loss + w * (pay[1] - pay[0]);
        let loss = loss + 0.0;
        for (((v, m), &mask), &own) in out
            .iter_mut()
            .zip(masses)
            .zip(&self.masks[p])
            .zip(&self.ranks[p])
        {
            let live = mask & blocked == 0;
            *m = if live { w } else { 0.0 };
            let payoff = if own > rank {
                win
            } else if own == rank {
                tie
            } else {
                loss
            };
            *v = if live { payoff } else { 0.0 };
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
        let Some(first) = reach.iter().position(|w| w.to_bits() != 0) else {
            return;
        };
        if payoffs.iter().all(|v| *v == 0.0) {
            return;
        }
        if let Some(sweep) = &self.narrow[player] {
            sweep.values(self, player, reach, payoffs, showdown, out, masses);
            return;
        }
        if showdown {
            if self.is_single_showdown(player, reach, payoffs, first) {
                self.single(player, first, reach[first], payoffs, out, masses);
                return;
            }
            if let Some(plan) = &self.indexed[player] {
                plan.values(self, player, reach, payoffs, out, masses);
                return;
            }
        } else if let Some(plan) = &self.indexed[player] {
            plan.fold::<false>(self, player, reach, payoffs[0], out, masses);
            return;
        }
        self.sweep(player, reach, payoffs, showdown, out, masses);
    }

    fn is_single_showdown(
        &self,
        player: usize,
        reach: &[f64],
        payoffs: [f64; 3],
        first: usize,
    ) -> bool {
        let q = 1 - player;
        // With more valid rows than two cards could block, every own hand
        // has a compatible opponent. A blocked singleton sums to +0.0.
        reach.len() >= 32
            && self.sorted[q].len() > self.max_blocked[q]
            && payoffs[0] < payoffs[1]
            && payoffs[0] < payoffs[2]
            && reach[first] > 0.0
            && reach[first + 1..].iter().all(|w| w.to_bits() == 0)
    }

    pub(super) fn supports_batched_river(&self, player: usize, limit: usize) -> bool {
        debug_assert!(limit <= MAX_FULL_BATCH_HANDS);
        self.combos
            .iter()
            .all(|combos| (64..=limit).contains(&combos.len()))
            && self.indexed[player].is_some()
    }

    pub(super) fn batched_river_into(&self, batch: RiverBatch<'_>) {
        self.indexed[batch.player]
            .as_ref()
            .unwrap()
            .batch(self, batch);
    }

    pub(super) fn batched_river_streamed_into(&self, batch: RiverBatch<'_>) {
        self.indexed[batch.player]
            .as_ref()
            .unwrap()
            .batch_streamed::<false>(self, batch);
    }

    pub(super) fn check_mass_into(
        &self,
        player: usize,
        reach: &[f64],
        payoffs: [f64; 3],
        values: &mut [f64],
        masses: &mut [f64],
    ) {
        masses.fill(0.0);
        self.values_into(player, reach, payoffs, true, values, masses);
        if payoffs == [0.0; 3] {
            self.masses_into(player, reach, masses);
        }
    }

    pub(super) fn supports_paired_values(&self, player: usize) -> bool {
        cfg!(any(
            test,
            all(target_arch = "wasm32", target_feature = "simd128")
        )) && self.combos.iter().all(|combos| combos.len() >= 64)
            && self.indexed[player].is_some()
    }

    pub(super) fn values_pair_into(
        &self,
        player: usize,
        reach: [&[f64]; 2],
        payoffs: [[f64; 3]; 2],
        showdown: bool,
        mut out: [&mut [f64]; 2],
        mut masses: [&mut [f64]; 2],
    ) {
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        if self.supports_paired_values(player) {
            if let Some(plan) = &self.indexed[player] {
                if plan.try_pair(
                    self,
                    player,
                    reach,
                    payoffs,
                    showdown,
                    &mut out,
                    &mut masses,
                ) {
                    return;
                }
            }
        }
        for ((weights, payoffs), (out, masses)) in reach
            .into_iter()
            .zip(payoffs)
            .zip(out.iter_mut().zip(masses.iter_mut()))
        {
            self.values_into(player, weights, payoffs, showdown, out, masses);
        }
    }

    // General fallback for arbitrary ranges. The caller zeros the output.
    fn sweep(
        &self,
        player: usize,
        reach: &[f64],
        payoffs: [f64; 3],
        showdown: bool,
        out: &mut [f64],
        masses: &mut [f64],
    ) {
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
        let small = reach.iter().sum::<f64>() * 1e-4;
        let mut lower = Marginal::zero();
        let mut tie = Marginal::zero();
        let mut cursor = 0;
        let mut k = 0;
        // The next lower prefix includes the current ties in sorted order.
        for group in &self.groups[player] {
            let start = group.lower_end as usize;
            for h in &self.sorted[q][cursor..start] {
                lower.add(h.combo, reach[h.id()]);
            }
            cursor = start;
            let tied = &self.sorted[q][start..group.tie_end as usize];
            for h in tied {
                tie.add(h.combo, reach[h.id()]);
            }
            for h in &self.sorted[player][k..group.own_end as usize] {
                let i = h.id();
                let m = masses[i];
                let same = self.same[player][i].map_or(0.0, |j| reach[j]);
                out[i] = if m > 0.0 && m <= small {
                    self.direct_value(player, i, reach, payoffs)
                } else {
                    m * payoffs[0]
                        + lower.compatible(h.combo, 0.0) * (payoffs[2] - payoffs[0])
                        + tie.compatible(h.combo, same) * (payoffs[1] - payoffs[0])
                };
            }
            k = group.own_end as usize;
            tie.total = 0.;
            for h in tied {
                tie.cards[h.combo.high as usize] = 0.;
                tie.cards[h.combo.low as usize] = 0.;
            }
        }
    }
}

#[cfg(test)]
mod bench;
