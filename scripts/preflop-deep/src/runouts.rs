use postflop_core::cards::{all_combos, Combo};
use postflop_core::evaluator::evaluate;
use std::collections::BTreeSet;
use std::thread;

pub const CLASSES: usize = 169;
const ALL_DEALS: usize = 1326 * 1225;
const BOARD_HOLDINGS: usize = 1081;
const PATH_UNITS: i32 = 16;

pub struct Hands {
    pub labels: Vec<String>,
    pub joint: Vec<f64>,
    holdings: Vec<Holding>,
}

struct Holding {
    combo: Combo,
    mask: u64,
    class: usize,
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
        let holdings: Vec<_> = combos
            .into_iter()
            .map(|combo| Holding {
                combo,
                mask: (1 << combo.high) | (1 << combo.low),
                class: labels.binary_search(&combo.label()).unwrap(),
            })
            .collect();
        let mut compatible = vec![0usize; CLASSES * CLASSES];
        for a in &holdings {
            for b in &holdings {
                if a.mask & b.mask == 0 {
                    compatible[a.class * CLASSES + b.class] += 1;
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
            holdings,
        }
    }
}

#[derive(Clone, Copy, Default)]
struct Tally {
    observations: i32,
    showdown: i32,
    fold_delta: i32,
    extra_stake: i32,
}

pub struct Runouts {
    pub minimum_class_pair_observations: i32,
    tallies: Vec<Tally>,
}

#[derive(Clone, Copy)]
struct RiverHand {
    score: u32,
    mask: u64,
    class: usize,
    bb_lead: i32,
    sb_bet: i32,
    sb_calls: bool,
    bb_calls: bool,
}

fn board_hands(board: [u8; 5], holdings: &[Holding], values: &mut Vec<RiverHand>) {
    let board_mask = board.iter().fold(0u64, |mask, card| mask | (1 << card));
    let mut cards = [0; 7];
    cards[..5].copy_from_slice(&board);
    values.clear();
    for holding in holdings.iter().filter(|hand| hand.mask & board_mask == 0) {
        cards[5..].copy_from_slice(&holding.combo.cards());
        values.push(RiverHand {
            score: evaluate(&cards),
            mask: holding.mask,
            class: holding.class,
            bb_lead: 0,
            sb_bet: 0,
            sb_calls: false,
            bb_calls: false,
        });
    }
    assert_eq!(values.len(), BOARD_HOLDINGS);
    values.sort_unstable_by_key(|hand| hand.score);
    let mut lower = 0;
    while lower < values.len() {
        let score = values[lower].score;
        let upper = lower + values[lower..].partition_point(|hand| hand.score == score);
        // Midrank percentile using all 1,081 board-legal hands. This is a
        // public-board feature of a single hand, not its equity against a range.
        let percentile = (lower + upper) * 50 / BOARD_HOLDINGS;
        for hand in &mut values[lower..upper] {
            hand.bb_lead = match percentile {
                0..12 => 1,
                90.. => 3,
                _ => 0,
            };
            hand.sb_bet = match percentile {
                0..15 => 1,
                82.. => 3,
                _ => 0,
            };
            hand.sb_calls = percentile >= 68;
            hand.bb_calls = percentile >= 58;
        }
        lower = upper;
    }
}

#[inline]
fn add_outcome(tallies: &mut [Tally], sb: RiverHand, bb: RiverHand, sign: i32) {
    // Independent fixed frequencies in quarters. Path masses in sixteenths.
    let bb_bets = 4 * bb.bb_lead;
    let sb_bets = (4 - bb.bb_lead) * sb.sb_bet;
    let bb_bets_called = bb_bets * i32::from(sb.sb_calls);
    let sb_bets_called = sb_bets * i32::from(bb.bb_calls);
    let row = &mut tallies[sb.class * CLASSES + bb.class];
    row.observations += 1;
    row.showdown += sign;
    row.fold_delta +=
        (sb_bets - sb_bets_called) * (1 - sign) - (bb_bets - bb_bets_called) * (1 + sign);
    row.extra_stake += (bb_bets_called + sb_bets_called) * sign;
}

fn accumulate(boards: &[[u8; 5]], holdings: &[Holding]) -> Vec<Tally> {
    let mut tallies = vec![Tally::default(); CLASSES * CLASSES];
    let mut values = Vec::with_capacity(BOARD_HOLDINGS);
    for &board in boards {
        board_hands(board, holdings, &mut values);
        for (index, a) in values.iter().copied().enumerate() {
            for b in values[..index].iter().copied() {
                if a.mask & b.mask == 0 {
                    let sign = i32::from(a.score > b.score);
                    add_outcome(&mut tallies, a, b, sign);
                    add_outcome(&mut tallies, b, a, -sign);
                }
            }
        }
    }
    tallies
}

fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9e3779b97f4a7c15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
    z ^ (z >> 31)
}

fn sample_boards(count: usize, mut seed: u64) -> Vec<[u8; 5]> {
    (0..count)
        .map(|_| {
            let mut board = [0; 5];
            for next in 0..board.len() {
                loop {
                    let card = (splitmix64(&mut seed) >> 32) as u32;
                    // Reject the remainder at the top of the integer range.
                    if card < u32::MAX / 52 * 52 {
                        let card = (card % 52) as u8;
                        if !board[..next].contains(&card) {
                            board[next] = card;
                            break;
                        }
                    }
                }
            }
            board
        })
        .collect()
}

impl Runouts {
    pub fn new(hands: &Hands, count: usize, seed: u64, workers: usize) -> Self {
        let boards = sample_boards(count, seed);
        let tallies = thread::scope(|scope| {
            let pieces = boards
                .chunks(boards.len().div_ceil(workers))
                .map(|slice| scope.spawn(move || accumulate(slice, &hands.holdings)))
                .collect::<Vec<_>>();
            let mut total = vec![Tally::default(); CLASSES * CLASSES];
            for piece in pieces {
                for (sum, part) in total.iter_mut().zip(piece.join().unwrap()) {
                    sum.observations += part.observations;
                    sum.showdown += part.showdown;
                    sum.fold_delta += part.fold_delta;
                    sum.extra_stake += part.extra_stake;
                }
            }
            total
        });
        let mut min_observations = i32::MAX;
        for a in 0..CLASSES {
            for b in 0..CLASSES {
                let at = a * CLASSES + b;
                let tally = tallies[at];
                let reversed = tallies[b * CLASSES + a];
                assert_eq!(tally.observations, reversed.observations);
                assert_eq!(tally.showdown, -reversed.showdown);
                assert_eq!(hands.joint[at] > 0.0, tally.observations > 0);
                if tally.observations > 0 {
                    min_observations = min_observations.min(tally.observations);
                }
            }
        }
        Self {
            minimum_class_pair_observations: min_observations,
            tallies,
        }
    }

    pub fn payoff(&self, at: usize, matched: f64, bet: f64) -> f64 {
        let tally = self.tallies[at];
        if tally.observations == 0 {
            return 0.0;
        }
        let n = f64::from(tally.observations);
        let showdown = f64::from(tally.showdown) / n;
        if bet == 0.0 {
            return matched * showdown;
        }
        let continued = f64::from(tally.fold_delta) / (f64::from(PATH_UNITS) * n);
        let extra = f64::from(tally.extra_stake) / (f64::from(PATH_UNITS) * n);
        let payoff = matched * (showdown + continued) + bet * extra;
        assert!(payoff.abs() <= matched + bet + 1e-10);
        payoff
    }
}
