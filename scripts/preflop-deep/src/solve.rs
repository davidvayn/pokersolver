use crate::runouts::{Hands, Runouts, CLASSES};

pub const NODES: usize = 6;
pub const IDS: [&str; NODES] = [
    "open",
    "vsOpen",
    "vsThreeBet",
    "vsFourBet",
    "vsFiveBet",
    "vsJam",
];
pub const ACTORS: [usize; NODES] = [0, 1, 0, 1, 0, 1];
pub const FOLD: usize = 0;
pub const CALL: usize = 1;
pub const RAISE: usize = 2;
pub const MIN_EXPORT_PROBABILITY: f64 = 0.00001;
pub const ACTION_LABELS: [&str; 3] = ["fold", "call", "raise"];
pub const ACTIONS: [&[usize]; NODES] = [
    &[FOLD, RAISE],
    &[FOLD, CALL, RAISE],
    &[FOLD, CALL, RAISE],
    &[FOLD, CALL, RAISE],
    &[FOLD, CALL, RAISE],
    &[FOLD, CALL],
];

type Reach = [f64; CLASSES];
pub type Rows = [[[f64; 3]; CLASSES]; NODES];

#[derive(Clone, Copy)]
pub struct PublicNode {
    pub investments: [f64; 2],
    pub raise_to: Option<f64>,
    pub river_bet: Option<f64>,
}

pub fn tree(depth: f64) -> [PublicNode; NODES] {
    let raises = [
        Some(2.5),
        Some(10.0),
        Some(25.0),
        Some(60.0),
        Some(depth),
        None,
    ];
    let mut investments = [0.5, 1.0];
    let mut last_raise = 1.0;
    std::array::from_fn(|n| {
        let actor = ACTORS[n];
        let matched = investments[1 - actor];
        let remaining = depth - matched;
        let pot = matched * 2.0;
        let river_bet = if n == 0 {
            None
        } else {
            Some(remaining.min(pot * (0.5 + 1.5 * remaining / (remaining + 8.0 * pot))))
        };
        let node = PublicNode {
            investments,
            raise_to: raises[n],
            river_bet,
        };
        if let Some(raise) = raises[n] {
            assert!(raise <= depth && raise - matched >= last_raise);
            investments[actor] = raise;
            last_raise = raise - matched;
        }
        node
    })
}

pub struct Game<'a> {
    pub nodes: [PublicNode; NODES],
    hands: &'a Hands,
    call_payoffs: [[Vec<f64>; 2]; NODES],
}

impl<'a> Game<'a> {
    pub fn new(depth: f64, hands: &'a Hands, runouts: &Runouts) -> Self {
        let nodes = tree(depth);
        let call_payoffs = std::array::from_fn(|n| {
            std::array::from_fn(|p| {
                let Some(bet) = nodes[n].river_bet else {
                    return Vec::new();
                };
                let matched = nodes[n].investments[1 - ACTORS[n]];
                (0..CLASSES * CLASSES)
                    .map(|at| {
                        let original = if p == 0 {
                            at
                        } else {
                            at % CLASSES * CLASSES + at / CLASSES
                        };
                        let payoff = hands.joint[original] * runouts.payoff(original, matched, bet);
                        if p == 0 {
                            payoff
                        } else {
                            -payoff
                        }
                    })
                    .collect()
            })
        });
        Self {
            nodes,
            hands,
            call_payoffs,
        }
    }

    // Backward induction over the one-raise-per-node path. Terminal values
    // integrate a class's full opponent distribution before any maximizing
    // action is chosen. Own reach is deliberately excluded from regrets.
    fn values(&self, player: usize, strategy: &Rows, improve: bool) -> (f64, Rows) {
        let mut actions = [[[0.0; 3]; CLASSES]; NODES];
        let opponent_reach = opponent_reaches(player, strategy);
        let mut child = [0.0; CLASSES];
        for n in (0..NODES).rev() {
            let actor = ACTORS[n];
            let own_choice = actor == player;
            let fold_payoff =
                self.nodes[n].investments[actor] * if own_choice { -1.0 } else { 1.0 };
            let fold_reach: Reach = std::array::from_fn(|h| {
                opponent_reach[n][h]
                    * if own_choice {
                        1.0
                    } else {
                        strategy[n][h][FOLD]
                    }
            });
            let call_reach: Reach = std::array::from_fn(|h| {
                opponent_reach[n][h]
                    * if own_choice {
                        1.0
                    } else {
                        strategy[n][h][CALL]
                    }
            });
            for (hand, child_value) in child.iter_mut().enumerate() {
                let class_row = hand * CLASSES..(hand + 1) * CLASSES;
                let fold = dot(&self.hands.joint[class_row.clone()], &fold_reach) * fold_payoff;
                let call = if n != 0 {
                    dot(&self.call_payoffs[n][player][class_row], &call_reach)
                } else {
                    0.0
                };
                if own_choice {
                    actions[n][hand] = [fold, call, *child_value];
                    let estimates = &actions[n][hand];
                    *child_value = if improve {
                        ACTIONS[n]
                            .iter()
                            .map(|&a| estimates[a])
                            .fold(f64::NEG_INFINITY, f64::max)
                    } else {
                        ACTIONS[n]
                            .iter()
                            .map(|&a| estimates[a] * strategy[n][hand][a])
                            .sum()
                    };
                } else {
                    *child_value += fold + call;
                }
            }
        }
        (child.iter().sum(), actions)
    }

    pub fn action_losses(&self, strategy: &Rows) -> Rows {
        let mut losses = [[[0.0; 3]; CLASSES]; NODES];
        for player in 0..2 {
            let (_, values) = self.values(player, strategy, false);
            let opponent_reach = opponent_reaches(player, strategy);
            for n in (player..NODES).step_by(2) {
                for hand in 0..CLASSES {
                    let range = hand * CLASSES..(hand + 1) * CLASSES;
                    let reach = dot(&self.hands.joint[range], &opponent_reach[n]);
                    assert!(reach.is_finite() && reach > 0.0);
                    let best = ACTIONS[n]
                        .iter()
                        .map(|&a| values[n][hand][a])
                        .fold(f64::NEG_INFINITY, f64::max);
                    for &a in ACTIONS[n] {
                        let loss = (best - values[n][hand][a]) / reach;
                        assert!(loss.is_finite() && loss >= 0.0);
                        losses[n][hand][a] = loss;
                    }
                }
            }
        }
        losses
    }

    pub fn check(&self, strategy: &Rows) -> (f64, f64) {
        let button = self.values(0, strategy, false).0;
        let bb = self.values(1, strategy, false).0;
        let button_response = self.values(0, strategy, true).0;
        let bb_response = self.values(1, strategy, true).0;
        assert!((button + bb).abs() < 1e-10);
        assert!(button_response >= button - 1e-10 && bb_response >= bb - 1e-10);
        (button, button_response + bb_response)
    }
}

fn opponent_reaches(player: usize, strategy: &Rows) -> [Reach; NODES] {
    let mut reaches = [[1.0; CLASSES]; NODES];
    for n in 0..NODES - 1 {
        reaches[n + 1] = reaches[n];
        if ACTORS[n] != player {
            for hand in 0..CLASSES {
                reaches[n + 1][hand] *= strategy[n][hand][RAISE];
            }
        }
    }
    reaches
}

fn dot(row: &[f64], range: &Reach) -> f64 {
    row.iter()
        .zip(range)
        .map(|(weight, reach)| weight * reach)
        .sum()
}

fn uniform_rows() -> Rows {
    std::array::from_fn(|n| {
        let probability = 1.0 / ACTIONS[n].len() as f64;
        let row = std::array::from_fn(|a| {
            if ACTIONS[n].contains(&a) {
                probability
            } else {
                0.0
            }
        });
        [row; CLASSES]
    })
}

pub fn train(game: &Game, iterations: usize) -> Rows {
    let mut average = [[[0.0; 3]; CLASSES]; NODES];
    let mut regrets = average;
    let mut strategy = uniform_rows();
    for iteration in 1..=iterations {
        let t = iteration as f64;
        let positive = t.powf(1.5);
        let positive_discount = positive / (positive + 1.0);
        for player in 0..2 {
            let (_, values) = game.values(player, &strategy, false);
            let mut own_reach = [t * t; CLASSES];
            for n in (player..NODES).step_by(2) {
                for (hand, reach) in own_reach.iter_mut().enumerate() {
                    let row = &mut strategy[n][hand];
                    let current: f64 = ACTIONS[n]
                        .iter()
                        .map(|&a| row[a] * values[n][hand][a])
                        .sum();
                    for &a in ACTIONS[n] {
                        average[n][hand][a] += *reach * row[a];
                        let r = &mut regrets[n][hand][a];
                        *r *= if *r > 0.0 { positive_discount } else { 0.5 };
                        *r += values[n][hand][a] - current;
                    }
                    *reach *= row[RAISE];
                    let total_positive: f64 = ACTIONS[n]
                        .iter()
                        .map(|&a| regrets[n][hand][a].max(0.0))
                        .sum();
                    for &a in ACTIONS[n] {
                        row[a] = if total_positive > 0.0 {
                            regrets[n][hand][a].max(0.0) / total_positive
                        } else {
                            1.0 / ACTIONS[n].len() as f64
                        };
                    }
                }
            }
        }
    }
    for node in &mut average {
        for row in node {
            let total: f64 = row.iter().sum();
            assert!(total.is_finite() && total > 0.0);
            for weight in row {
                *weight /= total;
            }
        }
    }
    average
}

pub fn prune_roundoff(rows: &mut Rows) -> (usize, f64) {
    let mut dropped_actions = 0;
    let mut max_dropped_mass = 0.0f64;
    for (n, node) in rows.iter_mut().enumerate() {
        for row in node {
            let mut removed = 0.0;
            for &a in ACTIONS[n] {
                if row[a] > 0.0 && row[a] < MIN_EXPORT_PROBABILITY {
                    dropped_actions += 1;
                    removed += row[a];
                    row[a] = 0.0;
                }
            }
            if removed > 0.0 {
                max_dropped_mass = max_dropped_mass.max(removed);
                let surviving_mass: f64 = row.iter().sum();
                assert!(surviving_mass > 0.0);
                for weight in row {
                    *weight /= surviving_mass;
                }
            }
        }
    }
    (dropped_actions, max_dropped_mass)
}

pub struct NodeStats {
    pub reach: f64,
    pub frequencies: [f64; 3],
    pub mixed_classes: usize,
}

pub fn summarize(hands: &Hands, rows: &Rows) -> [NodeStats; NODES] {
    let mut reaches = [[1.0; CLASSES]; 2];
    std::array::from_fn(|n| {
        let actor = ACTORS[n];
        let mut reach = 0.0;
        let mut mass = [0.0; 3];
        let mut mixed_classes = 0;
        for hand in 0..CLASSES {
            let joint = &hands.joint[hand * CLASSES..(hand + 1) * CLASSES];
            let weight = reaches[actor][hand] * dot(joint, &reaches[1 - actor]);
            let row = rows[n][hand];
            assert!(row
                .iter()
                .all(|&p| p.is_finite() && (0.0..=1.0).contains(&p)));
            assert!((row.iter().sum::<f64>() - 1.0).abs() < 1e-10);
            assert!(weight.is_finite() && weight >= 0.0);
            reach += weight;
            for &a in ACTIONS[n] {
                mass[a] += weight * row[a];
            }
            if reaches[actor][hand] >= 0.01 && row.iter().filter(|&&p| p >= 0.01).count() >= 2 {
                mixed_classes += 1;
            }
        }
        assert!(reach.is_finite() && reach > 0.0);
        for (r, strategy) in reaches[actor].iter_mut().zip(&rows[n]) {
            *r *= strategy[RAISE];
        }
        NodeStats {
            reach,
            frequencies: mass.map(|value| value / reach),
            mixed_classes,
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn matchup_action_values(
        game: &Game,
        runouts: &Runouts,
        strategy: &Rows,
        n: usize,
        player: usize,
        hands: [usize; 2],
    ) -> [f64; 3] {
        let actor = ACTORS[n];
        let node = game.nodes[n];
        let mut values = [0.0; 3];
        values[FOLD] = if actor == player {
            -node.investments[actor]
        } else {
            node.investments[actor]
        };
        if let Some(bet) = node.river_bet {
            let button_ev = runouts.payoff(
                hands[0] * CLASSES + hands[1],
                node.investments[1 - actor],
                bet,
            );
            values[CALL] = if player == 0 { button_ev } else { -button_ev };
        }
        if node.raise_to.is_some() {
            let child = matchup_action_values(game, runouts, strategy, n + 1, player, hands);
            let responder = ACTORS[n + 1];
            values[RAISE] = ACTIONS[n + 1]
                .iter()
                .map(|&a| strategy[n + 1][hands[responder]][a] * child[a])
                .sum();
        }
        values
    }

    #[test]
    fn action_losses_match_blocker_weighted_fixed_strategy_rollouts() {
        let hands = Hands::new();
        let runouts = Runouts::new(&hands, 32, 42, 1);
        let game = Game::new(100.0, &hands, &runouts);
        let mut strategy = uniform_rows();
        for (n, node) in strategy.iter_mut().enumerate() {
            if ACTIONS[n].contains(&RAISE) {
                for (hand, row) in node.iter_mut().enumerate() {
                    let raise = (hand % 10 + 1) as f64 / 20.0;
                    row[RAISE] = raise;
                    row[FOLD] = 1.0 - row[CALL] - raise;
                }
            }
        }
        let classes = ["AA", "AKs", "72o"].map(|label| {
            hands
                .labels
                .iter()
                .position(|candidate| candidate == label)
                .unwrap()
        });
        // An SB holding excluded from its baseline open still needs a cost.
        strategy[0][classes[2]] = [1.0, 0.0, 0.0];
        let losses = game.action_losses(&strategy);
        for n in 0..NODES {
            let player = ACTORS[n];
            for hero in classes {
                let mut weighted = [0.0; 3];
                let mut reach = 0.0;
                for villain in 0..CLASSES {
                    let compatible = hands.joint[hero * CLASSES + villain];
                    let opponent_actions: f64 = (0..n)
                        .filter(|&prior| ACTORS[prior] != player)
                        .map(|prior| strategy[prior][villain][RAISE])
                        .product();
                    let joint_reach = compatible * opponent_actions;
                    let deal = if player == 0 {
                        [hero, villain]
                    } else {
                        [villain, hero]
                    };
                    let matchup =
                        matchup_action_values(&game, &runouts, &strategy, n, player, deal);
                    reach += joint_reach;
                    for &a in ACTIONS[n] {
                        weighted[a] += matchup[a] * joint_reach;
                    }
                }
                let best = ACTIONS[n]
                    .iter()
                    .map(|&a| weighted[a] / reach)
                    .fold(f64::NEG_INFINITY, f64::max);
                for &a in ACTIONS[n] {
                    assert!((losses[n][hero][a] - (best - weighted[a] / reach)).abs() < 1e-10);
                }
            }
        }
    }

    #[test]
    fn export_prunes_only_positive_actions_strictly_below_the_threshold() {
        let mut rows = uniform_rows();
        let tiny = MIN_EXPORT_PROBABILITY * 0.9;
        rows[1][0] = [
            tiny,
            MIN_EXPORT_PROBABILITY,
            1.0 - tiny - MIN_EXPORT_PROBABILITY,
        ];
        rows[0][0] = [tiny, 0.0, 1.0 - tiny];

        let (dropped_actions, max_dropped_mass) = prune_roundoff(&mut rows);

        assert_eq!(dropped_actions, 2);
        assert_eq!(max_dropped_mass, tiny);
        assert_eq!(rows[0][0], [0.0, 0.0, 1.0]);
        assert_eq!(rows[1][0][0], 0.0);
        assert!(rows[1][0][1] >= MIN_EXPORT_PROBABILITY);
        assert!((rows[1][0].iter().sum::<f64>() - 1.0).abs() < 1e-15);
        assert_eq!(rows[0][1], [0.5, 0.0, 0.5]);
    }
}
