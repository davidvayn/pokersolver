use crate::continuation::{Continuation, LINES, STARTING_STAKES};
use postflop_core::cards::{all_combos, Combo};
use postflop_core::evaluator::evaluate;
use std::collections::BTreeSet;
use std::thread;

pub const CLASSES: usize = 169;
const ALL_DEALS: usize = 1326 * 1225;

pub struct Hands {
    pub labels: Vec<String>,
    pub joint: Vec<f64>,
    pub classes: Vec<usize>,
    masks: Vec<u64>,
    combos: Vec<Combo>,
    class_holdings: [Vec<usize>; CLASSES],
}

impl Hands {
    pub fn new() -> Self {
        let combos = all_combos();
        let labels: Vec<_> = combos
            .iter()
            .map(|combo| combo.label())
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect();
        assert_eq!(labels.len(), CLASSES);
        let classes: Vec<_> = combos
            .iter()
            .map(|combo| labels.binary_search(&combo.label()).unwrap())
            .collect();
        let masks: Vec<_> = combos
            .iter()
            .map(|combo| (1 << combo.high) | (1 << combo.low))
            .collect();
        let mut class_holdings: [Vec<usize>; CLASSES] = std::array::from_fn(|_| Vec::new());
        for (holding, &class) in classes.iter().enumerate() {
            class_holdings[class].push(holding);
        }
        let mut compatible = vec![0usize; CLASSES * CLASSES];
        for (i, (&a, &class_a)) in masks.iter().zip(&classes).enumerate() {
            for (&b, &class_b) in masks[..i].iter().zip(&classes) {
                if a & b == 0 {
                    compatible[class_a * CLASSES + class_b] += 1;
                    compatible[class_b * CLASSES + class_a] += 1;
                }
            }
        }
        assert_eq!(compatible.iter().sum::<usize>(), ALL_DEALS);
        let joint = compatible
            .into_iter()
            .map(|count| count as f64 / ALL_DEALS as f64)
            .collect();
        Self {
            labels,
            joint,
            classes,
            masks,
            combos,
            class_holdings,
        }
    }
}

#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
struct Features {
    buckets: [u8; 3],
    score: u32,
}

pub struct Deal {
    pub buckets: [[u8; 3]; 2],
    pub sign: f32,
}

struct Board {
    holdings: Vec<Features>,
}

pub struct Chance {
    boards: Vec<Board>,
}

#[inline]
fn mask(cards: &[u8]) -> u64 {
    cards.iter().fold(0, |mask, &card| mask | (1 << card))
}

fn board_features(board: [u8; 5], hands: &Hands) -> Board {
    let mut holdings = vec![Features::default(); hands.combos.len()];
    let mut ranked = Vec::with_capacity(1176);
    for street in 0..3 {
        street_features(
            &board[..street + 3],
            hands,
            street,
            &mut holdings,
            &mut ranked,
        );
    }
    Board { holdings }
}

const BOUNDARIES: [usize; 14] = [5, 10, 20, 30, 40, 50, 60, 70, 80, 87, 92, 96, 98, 99];
const STRAIGHTS: [u16; 10] = [
    0b1000000001111,
    31,
    62,
    124,
    248,
    496,
    992,
    1984,
    3968,
    7936,
];

fn street_features(
    board: &[u8],
    hands: &Hands,
    street: usize,
    features: &mut [Features],
    ranked: &mut Vec<(u32, usize)>,
) {
    let board_mask = mask(board);
    let mut cards = [0; 7];
    cards[..board.len()].copy_from_slice(board);
    ranked.clear();
    for (index, hand) in hands.combos.iter().enumerate() {
        if hands.masks[index] & board_mask == 0 {
            cards[board.len()..board.len() + 2].copy_from_slice(&hand.cards());
            ranked.push((evaluate(&cards[..board.len() + 2]), index));
        }
    }
    ranked.sort_unstable_by_key(|&(score, _)| score);
    let mut lower = 0;
    let mut cards_below = [0usize; 52];
    let opponents = 50 - board.len();
    let possible = opponents * (opponents - 1) / 2;
    let mut board_ranks = 0u16;
    let mut board_suits = [0u8; 4];
    for &card in board {
        board_ranks |= 1 << (card / 4);
        board_suits[(card % 4) as usize] += 1;
    }
    while lower < ranked.len() {
        let score = ranked[lower].0;
        let upper = lower + ranked[lower..].partition_point(|&(value, _)| value == score);
        let mut cards_equal = [0usize; 52];
        for &(_, index) in &ranked[lower..upper] {
            let hand = hands.combos[index];
            cards_equal[hand.high as usize] += 1;
            cards_equal[hand.low as usize] += 1;
        }
        for &(_, index) in &ranked[lower..upper] {
            let hand = hands.combos[index];
            let [a, b] = [hand.high as usize, hand.low as usize];
            let below = lower - cards_below[a] - cards_below[b];
            let equal = upper - lower + 1 - cards_equal[a] - cards_equal[b];
            let percentile = ((2 * below + equal) * 50) / possible;
            let strength = BOUNDARIES.partition_point(|&cutoff| percentile >= cutoff);
            let draws = if street == 2 {
                features[index].score = score;
                0
            } else {
                draw_tier(hand, score >> 24, board_ranks, board_suits)
            };
            features[index].buckets[street] = (strength * 3 + draws) as u8;
        }
        for (count, equal) in cards_below.iter_mut().zip(cards_equal) {
            *count += equal;
        }
        lower = upper;
    }
}

fn draw_tier(hand: Combo, category: u32, board_ranks: u16, board_suits: [u8; 4]) -> usize {
    if category >= 4 {
        return 0;
    }
    let [a, b] = hand.cards();
    let mut suits = board_suits;
    suits[(a % 4) as usize] += 1;
    suits[(b % 4) as usize] += 1;
    let flush_draw = [a, b].iter().any(|&card| suits[(card % 4) as usize] == 4);
    let own_ranks = (1 << (a / 4)) | (1 << (b / 4));
    let ranks = own_ranks | board_ranks;
    let mut outs = 0;
    for straight in STRAIGHTS {
        let missing = straight & !ranks;
        if missing.count_ones() == 1 && straight & own_ranks & !board_ranks != 0 {
            outs |= missing;
        }
    }
    if flush_draw || outs.count_ones() >= 2 {
        2
    } else {
        usize::from(outs != 0)
    }
}

pub struct Random(pub u64);

impl Random {
    #[inline]
    fn next(&mut self) -> u32 {
        self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        ((z ^ (z >> 31)) >> 32) as u32
    }

    #[inline]
    pub fn index(&mut self, length: usize) -> usize {
        // Rejection makes every private holding or board index equiprobable.
        let length = length as u32;
        let limit = u32::MAX / length * length;
        loop {
            let draw = self.next();
            if draw < limit {
                return (draw % length) as usize;
            }
        }
    }

    #[inline]
    pub fn unit(&mut self) -> f32 {
        (self.next() >> 8) as f32 / (1 << 24) as f32
    }
}

fn public_key(board: [u8; 5]) -> [u8; 5] {
    let mut best = [u8::MAX; 5];
    let suits = [0, 1, 2, 3];
    for a in suits {
        for b in suits.into_iter().filter(|&b| b != a) {
            for c in suits.into_iter().filter(|&c| c != a && c != b) {
                let rename = [a, b, c, 6 - a - b - c];
                let mut mapped = board.map(|card| card / 4 * 4 + rename[(card % 4) as usize]);
                mapped[..3].sort_unstable();
                best = best.min(mapped);
            }
        }
    }
    best
}

pub fn sample_boards(count: usize, seed: u64, used: &mut BTreeSet<[u8; 5]>) -> Vec<[u8; 5]> {
    let mut random = Random(seed);
    let mut boards = Vec::with_capacity(count);
    while boards.len() < count {
        let mut board = [0; 5];
        for next in 0..board.len() {
            loop {
                let card = random.index(52) as u8;
                if !board[..next].contains(&card) {
                    board[next] = card;
                    break;
                }
            }
        }
        if used.insert(public_key(board)) {
            boards.push(board);
        }
    }
    boards
}

fn sample_deal(board: &Board, hands: &Hands, a: usize, b: usize) -> Option<Deal> {
    let sb = board.holdings[a];
    let bb = board.holdings[b];
    if sb.score == 0 || bb.score == 0 || hands.masks[a] & hands.masks[b] != 0 {
        return None;
    }
    let sign = (i32::from(sb.score > bb.score) - i32::from(bb.score > sb.score)) as f32;
    Some(Deal {
        buckets: [sb.buckets, bb.buckets],
        sign,
    })
}

impl Chance {
    pub fn new(hands: &Hands, boards: &[[u8; 5]], workers: usize) -> Self {
        let boards = thread::scope(|scope| {
            let pieces = boards
                .chunks(boards.len().div_ceil(workers))
                .map(|slice| {
                    scope.spawn(move || {
                        slice
                            .iter()
                            .map(|&board| board_features(board, hands))
                            .collect::<Vec<_>>()
                    })
                })
                .collect::<Vec<_>>();
            pieces
                .into_iter()
                .flat_map(|piece| piece.join().unwrap())
                .collect()
        });
        Self { boards }
    }

    pub fn training_deal(
        &self,
        hands: &Hands,
        ranges: &[Vec<f64>; 2],
        random: &mut Random,
    ) -> Deal {
        loop {
            let index = self.boards.len();
            let board = &self.boards[random.index(index)];
            let [a, b] = ranges.each_ref().map(|cumulative| {
                let roll = f64::from(random.unit());
                cumulative.partition_point(|&p| p <= roll)
            });
            if let Some(deal) = sample_deal(board, hands, a, b) {
                return deal;
            }
        }
    }
}

pub struct Runouts {
    payoffs: Vec<[f64; LINES + 1]>,
}

impl Runouts {
    pub fn new(
        hands: &Hands,
        chance: &Chance,
        policies: &[Continuation],
        samples: usize,
        seed: u64,
        workers: usize,
    ) -> Self {
        let pair_count = CLASSES * CLASSES;
        let chunk = pair_count.div_ceil(workers);
        let payoffs = thread::scope(|scope| {
            let pieces = (0..pair_count)
                .step_by(chunk)
                .map(|start| {
                    scope.spawn(move || {
                        (start..(start + chunk).min(pair_count))
                            .map(|pair| {
                                if hands.joint[pair] == 0.0 {
                                    return [0.0; LINES + 1];
                                }
                                let (sb_class, bb_class) = (pair / CLASSES, pair % CLASSES);
                                let reverse = sb_class > bb_class;
                                let a_class = sb_class.min(bb_class);
                                let b_class = sb_class.max(bb_class);
                                let canonical_pair = a_class * CLASSES + b_class;
                                let mut random =
                                    Random(seed.wrapping_add((canonical_pair as u64) << 32));
                                let a = &hands.class_holdings[a_class];
                                let b = &hands.class_holdings[b_class];
                                let mut totals = [0.0; LINES + 1];
                                let mut accepted = 0;
                                let showdown_samples = samples * 16;
                                while accepted < showdown_samples {
                                    let board = &chance.boards[random.index(chance.boards.len())];
                                    let [a, b] =
                                        [a[random.index(a.len())], b[random.index(b.len())]];
                                    let (sb, bb) = if reverse { (b, a) } else { (a, b) };
                                    if let Some(deal) = sample_deal(board, hands, sb, bb) {
                                        let sign = f64::from(deal.sign);
                                        totals[LINES] += sign;
                                        if accepted < samples {
                                            for (line, (total, policy)) in
                                                totals.iter_mut().zip(policies).enumerate()
                                            {
                                                *total += policy.payoff(&deal)
                                                    - STARTING_STAKES[line % 4] * sign;
                                            }
                                        }
                                        accepted += 1;
                                    }
                                }
                                let mean_sign = totals[LINES] / showdown_samples as f64;
                                for (line, total) in totals[..LINES].iter_mut().enumerate() {
                                    *total = *total / samples as f64
                                        + STARTING_STAKES[line % 4] * mean_sign;
                                }
                                totals[LINES] = if sb_class == bb_class { 0.0 } else { mean_sign };
                                totals
                            })
                            .collect::<Vec<_>>()
                    })
                })
                .collect::<Vec<_>>();
            pieces
                .into_iter()
                .flat_map(|piece| piece.join().unwrap())
                .collect()
        });
        Self { payoffs }
    }

    #[cfg(test)]
    pub fn for_test(hands: &Hands) -> Self {
        let payoffs = hands
            .joint
            .iter()
            .enumerate()
            .map(|(pair, &weight)| {
                std::array::from_fn(|line| {
                    if weight == 0.0 {
                        0.0
                    } else {
                        (pair as f64 % 97.0 / 97.0 - 0.5) * (line + 1) as f64 / 10.0
                    }
                })
            })
            .collect();
        Self { payoffs }
    }

    pub fn payoff(&self, at: usize, node: usize, depth: f64) -> f64 {
        if node == 5 {
            self.payoffs[at][LINES] * depth
        } else {
            let offset = if depth == 100.0 { 0 } else { 4 };
            self.payoffs[at][offset + node - 1]
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn holdout_runouts_exclude_training_runouts_up_to_flop_order_and_suit_permutation() {
        let mut used = BTreeSet::new();
        let training = sample_boards(128, 123, &mut used);
        let holdout = sample_boards(128, 123, &mut used);
        let training_keys: BTreeSet<_> = training.into_iter().map(public_key).collect();
        assert!(holdout
            .into_iter()
            .map(public_key)
            .all(|key| !training_keys.contains(&key)));
        assert_eq!(
            public_key([0, 17, 38, 43, 5]),
            public_key([37, 3, 16, 42, 4])
        );
    }

    #[test]
    fn flop_and_turn_buckets_depend_only_on_cards_visible_on_that_street() {
        let hands = Hands::new();
        let first = board_features([0, 17, 38, 43, 5], &hands);
        let second = board_features([0, 17, 38, 43, 6], &hands);
        let third = board_features([0, 17, 38, 7, 8], &hands);
        for (a, (b, c)) in first
            .holdings
            .iter()
            .zip(second.holdings.iter().zip(&third.holdings))
        {
            assert_eq!(a.buckets[..2], b.buckets[..2]);
            assert_eq!(a.buckets[0], c.buckets[0]);
        }
    }

    #[test]
    fn sampled_all_in_showdown_is_seat_symmetric() {
        let hands = Hands::new();
        let boards = sample_boards(128, 123, &mut BTreeSet::new());
        let chance = Chance::new(&hands, &boards, 2);
        let runouts = Runouts::new(&hands, &chance, &[], 4, 345, 2);
        for a in 0..CLASSES {
            for b in 0..CLASSES {
                assert_eq!(
                    runouts.payoff(a * CLASSES + b, 5, 200.0),
                    -runouts.payoff(b * CLASSES + a, 5, 200.0)
                );
            }
        }
    }

    #[test]
    fn draw_detection_counts_private_straight_and_flush_outs() {
        let combo = Combo::new(24, 28);
        let board_ranks = (1 << 4) | (1 << 5) | (1 << 11);
        assert_eq!(draw_tier(combo, 0, board_ranks, [0, 1, 1, 1]), 2);
        assert_eq!(draw_tier(combo, 0, 1 << 11, [2, 1, 0, 0]), 2);
        assert_eq!(draw_tier(combo, 4, board_ranks, [2, 1, 0, 0]), 0);
    }
}
