//! Independent verification of the frozen policy. Profile and response have
//! the same opponent reach, so one walk can check both and every action EV.
use super::*;

#[cfg(test)]
#[path = "check_scalar.rs"]
mod scalar;
#[cfg(test)]
pub(super) use scalar::{verify_scalar, verify_values_scalar};

const MAX_COMBOS: usize = 32;

pub(super) struct ValueCheck {
    pub rows: usize,
    pub actions: usize,
    pub unavailable_rows: usize,
    pub maximum_error: f64,
}

pub(super) struct FrozenCheck {
    pub probability_error: f64,
    pub profile: [f64; 2],
    pub best: [f64; 2],
    pub values: ValueCheck,
}

pub(super) fn verify_frozen(
    game: &Game,
    frozen: &[Vec<f32>],
    stored: &[values::NodeValues],
    guard: &Guard,
) -> Result<FrozenCheck, String> {
    guard.check()?;
    let probability_error = game.check_probabilities(frozen)?;
    if game.combos.iter().any(|seat| seat.len() > MAX_COMBOS) {
        return Err("bundle structural budget exceeded".into());
    }
    if stored.len() != game.nodes.len() {
        return Err("incomplete frozen action values".into());
    }
    for (node, values) in game.nodes.iter().zip(stored) {
        let rows = match &node.kind {
            Kind::Decision { actor, .. } => game.boards[node.board].legal[*actor].len(),
            _ => 0,
        };
        if values.cells.len() != game.cells(node)
            || values.available.len() != rows
            || values.cells.iter().any(|v| !v.is_finite())
        {
            return Err("invalid frozen action-value dimensions or numbers".into());
        }
    }

    let masks = game
        .combos
        .each_ref()
        .map(|seat| seat.iter().map(|combo| card_mask(&combo.cards())).collect());
    let showdowns = Showdowns::new(game, &masks, guard)?;
    let mut verifier = Verifier {
        game,
        guard,
        frozen,
        stored,
        masks,
        showdowns,
        checked: vec![0; game.nodes.len()],
        maximum_error: 0.0,
    };

    let mut profile = [0.0; 2];
    let mut best = [0.0; 2];
    let joint_mass = game.joint_mass();
    for hero in 0..2 {
        for (own, weight) in game.prior[hero].iter().enumerate() {
            let mut opponents = [Reach::default(); MAX_COMBOS];
            let mut count = 0;
            for (hand, &weight) in game.prior[1 - hero].iter().enumerate() {
                if verifier.masks[hero][own] & verifier.masks[1 - hero][hand] == 0 && weight > 0.0 {
                    opponents[count] = Reach { hand, weight };
                    count += 1;
                }
            }
            let result = verifier.walk(game.root, hero, own, &opponents[..count])?;
            profile[hero] += weight * result[0];
            best[hero] += weight * result[1];
        }
        profile[hero] /= joint_mass;
        best[hero] /= joint_mass;
    }

    let mut values = ValueCheck {
        rows: 0,
        actions: 0,
        unavailable_rows: 0,
        maximum_error: verifier.maximum_error,
    };
    for (id, node) in game.nodes.iter().enumerate() {
        let Kind::Decision { children, .. } = &node.kind else {
            continue;
        };
        for (row, &available) in stored[id].available.iter().enumerate() {
            if available != (verifier.checked[id] & (1 << row) != 0) {
                return Err(
                    "action-value reach availability disagreed with independent checker".into(),
                );
            }
            if available {
                values.rows += 1;
                values.actions += children.len();
            } else {
                values.unavailable_rows += 1;
            }
        }
    }
    if values.maximum_error > EV_TOLERANCE {
        return Err("stored action-EV error exceeds unchanged gate".into());
    }
    guard.check()?;
    Ok(FrozenCheck {
        probability_error,
        profile,
        best,
        values,
    })
}

#[derive(Clone, Copy, Default)]
struct Reach {
    hand: usize,
    weight: f64,
}

fn mask_reach<'a>(
    opponents: &[Reach],
    masked: &'a mut [Reach; MAX_COMBOS],
    mut weight: impl FnMut(Reach) -> f64,
) -> &'a [Reach] {
    let mut count = 0;
    for &opponent in opponents {
        let weight = weight(opponent);
        if weight > 0.0 {
            masked[count] = Reach { weight, ..opponent };
            count += 1;
        }
    }
    &masked[..count]
}

fn policy_row(frozen: &[f32], row: usize, actions: usize) -> (&[f32], f64) {
    let cells = &frozen[row * actions..(row + 1) * actions];
    (cells, cells.iter().map(|v| f64::from(*v)).sum())
}

struct Verifier<'a> {
    game: &'a Game,
    guard: &'a Guard,
    frozen: &'a [Vec<f32>],
    stored: &'a [values::NodeValues],
    masks: [Vec<u64>; 2],
    showdowns: Showdowns,
    checked: Vec<u32>,
    maximum_error: f64,
}

impl Verifier<'_> {
    fn walk(
        &mut self,
        id: usize,
        hero: usize,
        own: usize,
        opponents: &[Reach],
    ) -> Result<[f64; 2], String> {
        self.guard.tick()?;
        if opponents.is_empty() {
            return Ok([0.0; 2]);
        }
        let node = &self.game.nodes[id];
        let result = match &node.kind {
            Kind::Terminal { terminal, invested } => {
                let mut value = 0.0;
                for &Reach { hand, weight } in opponents {
                    let utility = match terminal {
                        Terminal::Fold { winner } => {
                            if *winner == hero {
                                invested[1 - hero]
                            } else {
                                -invested[hero]
                            }
                        }
                        Terminal::Showdown => {
                            let (a, b, sign) = if hero == 0 {
                                (own, hand, 1.0)
                            } else {
                                (hand, own, -1.0)
                            };
                            sign * self.showdowns.equity(node.board, self.game.pair(a, b))
                                * (invested[0] + invested[1])
                                / 2.0
                                + (invested[1 - hero] - invested[hero]) / 2.0
                        }
                    };
                    value += weight * utility;
                }
                [value; 2]
            }
            Kind::Chance { children, divisor } => {
                let mut result = [0.0; 2];
                let mut masked = [Reach::default(); MAX_COMBOS];
                for (card, child) in children {
                    let card = 1u64 << card;
                    if self.masks[hero][own] & card != 0 {
                        continue;
                    }
                    let next = mask_reach(opponents, &mut masked, |opponent| {
                        if self.masks[1 - hero][opponent.hand] & card != 0 {
                            0.0
                        } else {
                            opponent.weight / divisor
                        }
                    });
                    let [profile, best] = self.walk(*child, hero, own, next)?;
                    result[0] += profile;
                    result[1] += best;
                }
                result
            }
            Kind::Decision { actor, children } if *actor == hero => {
                let row = self.game.boards[node.board].rows[hero][own].unwrap();
                let rows = &self.stored[id];
                if !rows.available[row] {
                    return Err("missing reachable action values".into());
                }
                let mass: f64 = opponents.iter().map(|opponent| opponent.weight).sum();
                let actions = children.len();
                let (policy, sum) = policy_row(&self.frozen[id], row, actions);
                let mut value = -0.0;
                let mut response = f64::NEG_INFINITY;
                for (action, child) in children.iter().enumerate() {
                    // Inspect every own action, even when the policy assigns it zero weight.
                    let [profile, best] = self.walk(*child, hero, own, opponents)?;
                    let error =
                        (f64::from(rows.cells[row * actions + action]) - profile / mass).abs();
                    if !error.is_finite() {
                        return Err("nonfinite independent action-EV discrepancy".into());
                    }
                    self.maximum_error = self.maximum_error.max(error);
                    value += profile * (f64::from(policy[action]) / sum);
                    response = response.max(best);
                }
                self.checked[id] |= 1 << row;
                [value, response]
            }
            Kind::Decision { actor, children } => {
                let mut rows = [(&[][..], 0.0); MAX_COMBOS];
                for opponent in opponents {
                    let row = self.game.boards[node.board].rows[*actor][opponent.hand].unwrap();
                    rows[opponent.hand] = policy_row(&self.frozen[id], row, children.len());
                }
                let mut result = [-0.0; 2];
                let mut masked = [Reach::default(); MAX_COMBOS];
                for (action, child) in children.iter().enumerate() {
                    let next = mask_reach(opponents, &mut masked, |opponent| {
                        let (policy, sum) = rows[opponent.hand];
                        opponent.weight * (f64::from(policy[action]) / sum)
                    });
                    let [profile, best] = self.walk(*child, hero, own, next)?;
                    result[0] += profile;
                    result[1] += best;
                }
                result
            }
        };
        Ok(result)
    }
}

fn card_mask(cards: &[u8]) -> u64 {
    cards.iter().fold(0, |mask, card| mask | (1 << card))
}

#[derive(Clone, Copy, Default)]
struct RunoutScore {
    net_wins: i16,
    count: u16,
}

struct Showdowns {
    // Public nodes and policy rows retain ordered arrivals. Only terminal
    // showdown payoffs share the unordered final board.
    slots: Vec<usize>,
    equity: Vec<f64>,
    pairs: usize,
}

impl Showdowns {
    fn new(game: &Game, masks: &[Vec<u64>; 2], guard: &Guard) -> Result<Self, String> {
        const DECK: usize = 52;
        let root = &game.boards[game.nodes[game.root].board].cards;
        let root_len = root.len();
        let slots = match root_len {
            3 => 1 + DECK + DECK * (DECK - 1) / 2,
            4 => 1 + DECK,
            5 => 1,
            _ => return Err("invalid checker board".into()),
        };
        let pairs = masks[0].len() * masks[1].len();
        let mut scores = vec![RunoutScore::default(); slots * pairs];
        let mut compatible = Vec::new();
        for (a, left) in masks[0].iter().enumerate() {
            for (b, right) in masks[1].iter().enumerate() {
                if left & right == 0 {
                    compatible.push((a, b, game.pair(a, b), left | right));
                }
            }
        }

        let mut settle = |public: &[u8; 5], runout_slots: &[usize]| -> Result<(), String> {
            guard.tick()?;
            let public_mask = card_mask(public);
            let mut ranks = [[0; MAX_COMBOS]; 2];
            let mut hand = [0; 7];
            hand[..5].copy_from_slice(public);
            for (seat, combos) in game.combos.iter().enumerate() {
                for (i, combo) in combos.iter().enumerate() {
                    if masks[seat][i] & public_mask == 0 {
                        hand[5..].copy_from_slice(&combo.cards());
                        ranks[seat][i] = evaluate(&hand);
                    }
                }
            }
            for &(a, b, pair, blocked) in &compatible {
                if blocked & public_mask != 0 {
                    continue;
                }
                let delta = match ranks[0][a].cmp(&ranks[1][b]) {
                    std::cmp::Ordering::Greater => 1,
                    std::cmp::Ordering::Less => -1,
                    std::cmp::Ordering::Equal => 0,
                };
                for slot in runout_slots {
                    let score = &mut scores[slot * pairs + pair];
                    score.net_wins += delta;
                    score.count += 1;
                }
            }
            Ok(())
        };

        let remaining = (0..DECK as u8)
            .filter(|card| !root.contains(card))
            .collect::<Vec<_>>();
        let mut public = [0; 5];
        public[..root_len].copy_from_slice(root);
        match root_len {
            3 => {
                for (i, &turn) in remaining.iter().enumerate() {
                    public[3] = turn;
                    for &river in &remaining[i + 1..] {
                        public[4] = river;
                        settle(
                            &public,
                            &[
                                0,
                                1 + usize::from(turn),
                                1 + usize::from(river),
                                Self::slot(&public[3..]),
                            ],
                        )?;
                    }
                }
            }
            4 => {
                for river in remaining {
                    public[4] = river;
                    settle(&public, &[0, Self::slot(&public[4..])])?;
                }
            }
            5 => settle(&public, &[0])?,
            _ => unreachable!(),
        }

        let mut board_slots = Vec::with_capacity(game.boards.len());
        for board in &game.boards {
            guard.tick()?;
            let slot = Self::slot(&board.cards[root_len..]);
            let expected = match board.cards.len() {
                3 => 990,
                4 => 44,
                5 => 1,
                _ => return Err("invalid checker board".into()),
            };
            let public = card_mask(&board.cards);
            for &(_, _, pair, blocked) in &compatible {
                let count = if blocked & public == 0 { expected } else { 0 };
                if scores[slot * pairs + pair].count != count {
                    return Err("independent all-in card-removal count disagreed".into());
                }
            }
            board_slots.push(slot);
        }
        // Integer win/loss sums are exact. Divide once by the same count as
        // direct pair enumeration before using the original f64 payoffs.
        let equity = scores
            .into_iter()
            .map(|score| {
                if score.count == 0 {
                    0.0
                } else {
                    f64::from(score.net_wins) / f64::from(score.count)
                }
            })
            .collect();
        Ok(Self {
            slots: board_slots,
            equity,
            pairs,
        })
    }

    fn slot(arrivals: &[u8]) -> usize {
        match *arrivals {
            [] => 0,
            [card] => 1 + usize::from(card),
            [a, b] => {
                let high = usize::from(a.max(b));
                let low = usize::from(a.min(b));
                1 + 52 + high * (high - 1) / 2 + low
            }
            _ => unreachable!(),
        }
    }

    fn equity(&self, board: usize, pair: usize) -> f64 {
        self.equity[self.slots[board] * self.pairs + pair]
    }
}
