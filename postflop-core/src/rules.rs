use crate::{
    game::{GameSpec, MAX_CHIPS},
    invalid, CoreError,
};
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "kebab-case", deny_unknown_fields)]
pub enum Size {
    Pot {
        #[serde(rename = "basisPoints")]
        basis_points: u32,
    },
    To {
        chips: u64,
    },
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct StreetGrid {
    pub bets: [Vec<Size>; 2],
    pub raises: [Vec<Size>; 2],
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct BettingRules {
    pub min_bet: u64,
    pub max_raises: Option<u16>,
    pub include_all_in: bool,
    pub streets: [StreetGrid; 3],
}
impl BettingRules {
    pub fn validate(&mut self) -> Result<(), CoreError> {
        if self.min_bet == 0 || self.min_bet > MAX_CHIPS {
            return Err(invalid("betting", "invalid minimum bet"));
        }
        for street in &mut self.streets {
            for grid in street.bets.iter_mut().chain(street.raises.iter_mut()) {
                if grid.len() > 16 {
                    return Err(invalid(
                        "betting",
                        "size grid exceeds bounded v1 input capacity (16)",
                    ));
                }
                for size in grid.iter() {
                    match size {
                        Size::Pot { basis_points }
                            if *basis_points == 0 || *basis_points > 1_000_000 =>
                        {
                            return Err(invalid("betting", "pot size must be in (0,100] times pot"))
                        }
                        Size::To { chips } if *chips == 0 || *chips > MAX_CHIPS => {
                            return Err(invalid("betting", "invalid fixed target"))
                        }
                        _ => {}
                    }
                }
                grid.sort();
                if grid.windows(2).any(|w| w[0] == w[1]) {
                    return Err(invalid("betting", "duplicate configured size"));
                }
            }
        }
        Ok(())
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum Phase {
    Decision,
    Chance,
    Fold,
    Showdown,
}

#[derive(Clone, Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct State {
    pub board: Vec<u8>,
    pub pot_before_street: u64,
    pub stacks: [u64; 2],
    pub street_bets: [u64; 2],
    pub to_act: Option<u8>,
    pub acted: [bool; 2],
    pub last_full_raise: u64,
    pub raises: u16,
    pub phase: Phase,
    pub winner: Option<u8>,
}

#[derive(Clone, Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Action {
    pub id: String,
    pub kind: &'static str,
    pub target: Option<u64>,
    pub all_in: bool,
}

impl State {
    pub(crate) fn root(g: &GameSpec) -> Self {
        Self {
            board: g.board.clone(),
            pot_before_street: g.pot_before_street,
            stacks: g.stacks,
            street_bets: g.street_bets,
            to_act: Some(g.to_act),
            acted: g.acted,
            last_full_raise: g.last_full_raise,
            raises: g.raises,
            phase: Phase::Decision,
            winner: None,
        }
    }
    pub fn pot(&self) -> u64 {
        self.pot_before_street + self.street_bets.iter().sum::<u64>()
    }
    pub fn total_chips(&self) -> u64 {
        self.pot() + self.stacks.iter().sum::<u64>()
    }
    pub fn actions(&self, rules: &BettingRules) -> Vec<Action> {
        if self.phase != Phase::Decision {
            return vec![];
        }
        let p = self.to_act.expect("decision actor") as usize;
        let q = 1 - p;
        let high = self.street_bets[0].max(self.street_bets[1]);
        let call = high - self.street_bets[p];
        let mut actions = vec![];
        if call > 0 {
            actions.push(Action {
                id: "fold".into(),
                kind: "fold",
                target: None,
                all_in: false,
            });
            actions.push(Action {
                id: "call".into(),
                kind: "call",
                target: None,
                all_in: self.stacks[p] <= call,
            });
        } else {
            actions.push(Action {
                id: "check".into(),
                kind: "check",
                target: None,
                all_in: false,
            });
        }
        let own_cap = self.street_bets[p] + self.stacks[p];
        let cap = own_cap.min(self.street_bets[q] + self.stacks[q]);
        if cap <= high
            || self.stacks[q] == 0
            || self.acted[p]
            || high > 0 && rules.max_raises.is_some_and(|max| self.raises >= max)
        {
            return actions;
        }
        let street = &rules.streets[self.board.len() - 3];
        let grid = if high == 0 {
            &street.bets[p]
        } else {
            &street.raises[p]
        };
        let minimum = if high == 0 {
            rules.min_bet
        } else {
            self.last_full_raise
        };
        let mut targets = vec![];
        for size in grid {
            let target = match size {
                Size::To { chips } => *chips,
                Size::Pot { basis_points } => {
                    let base = if high == 0 {
                        self.pot()
                    } else {
                        self.pot() + call
                    };
                    let increment = ((base as u128 * *basis_points as u128 + 5000) / 10000)
                        .min(MAX_CHIPS as u128) as u64;
                    high.saturating_add(increment)
                }
            }
            .min(cap);
            if target > high && (target - high >= minimum || target == cap) {
                targets.push(target);
            }
        }
        if rules.include_all_in {
            targets.push(cap);
        }
        targets.sort_unstable();
        targets.dedup();
        actions.extend(targets.into_iter().map(|target| Action {
            id: format!("wager:{target}"),
            kind: if high == 0 { "bet" } else { "raise" },
            target: Some(target),
            all_in: target == own_cap,
        }));
        actions
    }
    pub fn play(&self, id: &str, rules: &BettingRules) -> Result<Self, CoreError> {
        let action = self
            .actions(rules)
            .into_iter()
            .find(|a| a.id == id)
            .ok_or_else(|| invalid("action", "action is not legal in the configured tree"))?;
        let mut next = self.clone();
        let p = self.to_act.unwrap() as usize;
        let q = 1 - p;
        let high = self.street_bets[0].max(self.street_bets[1]);
        if action.kind == "fold" {
            next.phase = Phase::Fold;
            next.winner = Some(q as u8);
            next.to_act = None;
            return Ok(next);
        }
        if let Some(target) = action.target {
            let full = target - high
                >= if high == 0 {
                    rules.min_bet
                } else {
                    self.last_full_raise
                };
            let amount = target - self.street_bets[p];
            next.stacks[p] -= amount;
            next.street_bets[p] = target;
            if high > 0 {
                next.raises = next
                    .raises
                    .checked_add(1)
                    .ok_or_else(|| invalid("betting", "raise counter overflow"))?;
            }
            if full {
                next.last_full_raise = target - high;
                next.acted[q] = false;
            }
        } else if action.kind == "call" {
            let amount = (high - self.street_bets[p]).min(self.stacks[p]);
            next.stacks[p] -= amount;
            next.street_bets[p] += amount;
        }
        next.acted[p] = true;
        next.to_act = Some(q as u8);
        if action.kind == "call"
            || next.street_bets[0] == next.street_bets[1] && next.acted == [true, true]
        {
            next.close_round();
        }
        debug_assert_eq!(next.total_chips(), self.total_chips());
        Ok(next)
    }
    fn close_round(&mut self) {
        let matched = self.street_bets[0].min(self.street_bets[1]);
        for p in 0..2 {
            self.stacks[p] += self.street_bets[p] - matched;
        }
        self.pot_before_street += matched * 2;
        self.street_bets = [0, 0];
        self.to_act = None;
        self.phase = if self.board.len() == 5 {
            Phase::Showdown
        } else {
            Phase::Chance
        };
    }
    pub fn deal(&self, card: u8, rules: &BettingRules) -> Result<Self, CoreError> {
        if self.phase != Phase::Chance || card >= 52 || self.board.contains(&card) {
            return Err(invalid(
                "chance",
                "invalid public card or not awaiting chance",
            ));
        }
        let mut next = self.clone();
        next.board.push(card);
        next.acted = [false, false];
        next.raises = 0;
        next.last_full_raise = rules.min_bet;
        if next.stacks.contains(&0) {
            next.phase = if next.board.len() == 5 {
                Phase::Showdown
            } else {
                Phase::Chance
            };
        } else {
            next.phase = Phase::Decision;
            next.to_act = Some(0);
        }
        Ok(next)
    }
}
