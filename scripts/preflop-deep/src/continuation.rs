use crate::runouts::{Chance, Deal, Hands, Random, CLASSES};
use crate::solve::{Rows, ACTORS, CALL, RAISE};

const BUCKETS: usize = 15 * 3;
const NO_NODE: usize = usize::MAX;
const RANGE_EXPLORATION: f64 = 0.05;

pub const LINES: usize = 8;
pub const STARTING_STAKES: [f64; 4] = [2.5, 10.0, 25.0, 60.0];

pub struct Continuation {
    nodes: Vec<Node>,
    policy: Vec<[f32; 3]>,
    pub first_bet: f64,
}

#[derive(Clone, Copy)]
enum Outcome {
    Node(usize),
    Showdown(f32),
    Fold(f32),
}

#[derive(Clone, Copy)]
struct Node {
    actor: usize,
    street: usize,
    actions: [Outcome; 3],
    count: usize,
}

#[derive(Clone, Copy)]
enum Decision {
    First,
    AfterCheck,
    FacingBet { amount: f64 },
    FacingRaise { amount: f64 },
}

#[derive(Clone, Copy)]
struct State {
    street: usize,
    matched: f64,
    actor: usize,
    decision: Decision,
}

struct Builder {
    nodes: Vec<Node>,
    depth: f64,
}

impl Builder {
    fn next_street(&mut self, street: usize, matched: f64) -> Outcome {
        if street == 2 || matched >= self.depth {
            Outcome::Showdown(matched as f32)
        } else {
            self.node(State {
                street: street + 1,
                matched,
                actor: 1,
                decision: Decision::First,
            })
        }
    }

    fn node(&mut self, state: State) -> Outcome {
        let State {
            street,
            matched,
            actor,
            decision,
        } = state;
        let other = 1 - actor;
        let fold = Outcome::Fold(matched as f32 * if actor == 0 { -1.0 } else { 1.0 });
        let (actions, count) = match decision {
            Decision::First | Decision::AfterCheck => {
                let check = match decision {
                    Decision::First => self.node(State {
                        actor: other,
                        decision: Decision::AfterCheck,
                        ..state
                    }),
                    _ => self.next_street(street, matched),
                };
                let amount = bet_size(self.depth, street, matched);
                let bet = self.node(State {
                    actor: other,
                    decision: Decision::FacingBet { amount },
                    ..state
                });
                ([check, bet, Outcome::Node(NO_NODE)], 2)
            }
            Decision::FacingBet { amount } => {
                let call = self.next_street(street, (matched + amount).min(self.depth));
                let stack = self.depth - matched;
                if amount >= stack {
                    ([fold, call, Outcome::Node(NO_NODE)], 2)
                } else {
                    // Raise about half the pot after calling. Cap at the
                    // effective stack and honor the minimum full raise.
                    let raise_to = (amount + (matched + amount).max(amount)).min(stack);
                    let raise = self.node(State {
                        matched: matched + amount,
                        actor: other,
                        decision: Decision::FacingRaise {
                            amount: raise_to - amount,
                        },
                        ..state
                    });
                    ([fold, call, raise], 3)
                }
            }
            Decision::FacingRaise { amount } => {
                let call = self.next_street(street, (matched + amount).min(self.depth));
                ([fold, call, Outcome::Node(NO_NODE)], 2)
            }
        };
        let index = self.nodes.len();
        self.nodes.push(Node {
            actor,
            street,
            actions,
            count,
        });
        Outcome::Node(index)
    }
}

fn bet_size(depth: f64, street: usize, matched: f64) -> f64 {
    let remaining = depth - matched;
    let geometric_fraction = ((depth / matched).powf(1.0 / (3 - street) as f64) - 1.0) / 2.0;
    (2.0 * matched * geometric_fraction.clamp(0.33, 1.5)).min(remaining)
}

#[derive(Clone, Copy, Default)]
struct Info {
    regret: [f32; 3],
    average: [f32; 3],
}

fn probabilities(weights: [f32; 3], count: usize) -> [f32; 3] {
    let total: f32 = weights[..count].iter().sum();
    if total > 0.0 {
        weights.map(|value| value / total)
    } else if count == 2 {
        [0.5, 0.5, 0.0]
    } else {
        [1.0 / 3.0; 3]
    }
}

struct Trainer<'a> {
    nodes: &'a [Node],
    infos: Vec<Info>,
}

impl Trainer<'_> {
    fn traverse(
        &mut self,
        outcome: Outcome,
        deal: &Deal,
        player: usize,
        random: &mut Random,
        average_weight: f32,
    ) -> f32 {
        match outcome {
            Outcome::Showdown(stake) => stake * deal.sign,
            Outcome::Fold(value) => value,
            Outcome::Node(index) => {
                let node = self.nodes[index];
                let bucket = deal.buckets[node.actor][node.street] as usize;
                let info_index = index * BUCKETS + bucket;
                let info = &mut self.infos[info_index];
                let policy = probabilities(info.regret.map(|value| value.max(0.0)), node.count);
                if player != node.actor {
                    for (sum, probability) in info.average.iter_mut().zip(policy) {
                        *sum += average_weight * probability;
                    }
                    let roll = random.unit();
                    let action = if roll < policy[0] {
                        0
                    } else if node.count == 2 || roll < policy[0] + policy[1] {
                        1
                    } else {
                        2
                    };
                    return self.traverse(
                        node.actions[action],
                        deal,
                        player,
                        random,
                        average_weight,
                    );
                }
                let mut values = [0.0; 3];
                let mut expected = 0.0;
                for action in 0..node.count {
                    values[action] =
                        self.traverse(node.actions[action], deal, player, random, average_weight);
                    expected += policy[action] * values[action];
                }
                let utility = if player == 0 { 1.0 } else { -1.0 };
                for (regret, value) in self.infos[info_index]
                    .regret
                    .iter_mut()
                    .zip(&values)
                    .take(node.count)
                {
                    *regret += utility * (value - expected);
                }
                expected
            }
        }
    }
}

pub fn line_ranges(rows: &Rows, call_node: usize) -> [[f64; CLASSES]; 2] {
    let mut reach = [[1.0; CLASSES]; 2];
    for n in 0..=call_node {
        let action = if n == call_node { CALL } else { RAISE };
        for (weight, row) in reach[ACTORS[n]].iter_mut().zip(&rows[n]) {
            *weight *= row[action];
        }
    }
    reach
}

fn proposal(hands: &Hands, prior: &Rows, update: Option<&Rows>, call_node: usize) -> [Vec<f64>; 2] {
    let prior = line_ranges(prior, call_node);
    let update = update.map(|rows| line_ranges(rows, call_node));
    std::array::from_fn(|actor| {
        let normalize = |reach: &[f64; CLASSES]| {
            let total: f64 = hands.classes.iter().map(|&class| reach[class]).sum();
            assert!(total.is_finite() && total > 0.0);
            let uniform = RANGE_EXPLORATION / hands.classes.len() as f64;
            hands
                .classes
                .iter()
                .map(|&class| uniform + (1.0 - RANGE_EXPLORATION) * reach[class] / total)
                .collect::<Vec<_>>()
        };
        let mut weights = normalize(&prior[actor]);
        if let Some(update) = &update {
            for (weight, newer) in weights.iter_mut().zip(normalize(&update[actor])) {
                *weight = 0.25 * *weight + 0.75 * newer;
            }
        }
        let mut cumulative = 0.0;
        weights.iter_mut().for_each(|weight| {
            cumulative += *weight;
            *weight = cumulative;
        });
        *weights.last_mut().unwrap() = 1.0;
        weights
    })
}

impl Continuation {
    pub fn train(
        line: usize,
        hands: &Hands,
        chance: &Chance,
        prior: &Rows,
        update: Option<&Rows>,
        samples: usize,
        seed: u64,
    ) -> Self {
        let depth = [100.0, 200.0][line / 4];
        let matched = STARTING_STAKES[line % 4];
        let mut builder = Builder {
            nodes: Vec::new(),
            depth,
        };
        let root = builder.node(State {
            street: 0,
            matched,
            actor: 1,
            decision: Decision::First,
        });
        let nodes = builder.nodes;
        let mut trainer = Trainer {
            nodes: &nodes,
            infos: vec![Info::default(); nodes.len() * BUCKETS],
        };
        let range = proposal(hands, prior, update, line % 4 + 1);
        let mut random = Random(seed);
        for t in 0..samples {
            let deal = chance.training_deal(hands, &range, &mut random);
            // Ramp the average weight up to give the initial policy less weight.
            let weight = t as f32 / samples as f32;
            trainer.traverse(root, &deal, t % 2, &mut random, weight);
        }
        let policy = trainer
            .infos
            .into_iter()
            .enumerate()
            .map(|(index, info)| {
                let count = nodes[index / BUCKETS].count;
                let weights = if info.average.iter().sum::<f32>() > 0.0 {
                    info.average
                } else {
                    info.regret.map(|regret| regret.max(0.0))
                };
                probabilities(weights, count)
            })
            .collect();
        Self {
            nodes,
            policy,
            first_bet: bet_size(depth, 0, matched),
        }
    }

    fn value(&self, outcome: Outcome, deal: &Deal) -> f32 {
        match outcome {
            Outcome::Showdown(stake) => stake * deal.sign,
            Outcome::Fold(value) => value,
            Outcome::Node(index) => {
                let node = self.nodes[index];
                let policy =
                    self.policy[index * BUCKETS + deal.buckets[node.actor][node.street] as usize];
                let mut value = 0.0;
                for (&outcome, probability) in node.actions.iter().zip(policy).take(node.count) {
                    if probability > 0.0 {
                        value += probability * self.value(outcome, deal);
                    }
                }
                value
            }
        }
    }

    pub fn payoff(&self, deal: &Deal) -> f64 {
        f64::from(self.value(Outcome::Node(self.nodes.len() - 1), deal))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn postflop_fold_accounts_for_chips_committed_before_the_facing_raise() {
        let mut builder = Builder {
            nodes: Vec::new(),
            depth: 100.0,
        };
        let Outcome::Node(index) = builder.node(State {
            street: 2,
            matched: 10.0,
            actor: 0,
            decision: Decision::FacingBet { amount: 20.0 },
        }) else {
            unreachable!()
        };
        let [Outcome::Fold(facing_bet), Outcome::Showdown(called_bet), Outcome::Node(raise)] =
            builder.nodes[index].actions
        else {
            unreachable!()
        };
        let [Outcome::Fold(facing_raise), Outcome::Showdown(called_raise), _] =
            builder.nodes[raise].actions
        else {
            unreachable!()
        };
        assert_eq!(
            [facing_bet, called_bet, facing_raise, called_raise],
            [-10.0, 30.0, 30.0, 60.0]
        );
    }
}
