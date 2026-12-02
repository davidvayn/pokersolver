use crate::{
    cards::{all_combos, Combo},
    invalid,
    payoff::PayoffRules,
    rules::{BettingRules, State},
    CoreError,
};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

pub const MAX_CHIPS: u64 = 9_007_199_254_740_991;
pub const MAX_REQUEST_BYTES: usize = 1_048_576;

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct ComboWeight {
    pub combo_key: u16,
    pub weight: f64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct GameSpec {
    pub schema_version: u32,
    pub units_per_bb: u32,
    pub board: Vec<u8>,
    pub pot_before_street: u64,
    pub stacks: [u64; 2],
    pub street_bets: [u64; 2],
    pub to_act: u8,
    pub acted: [bool; 2],
    pub last_full_raise: u64,
    pub raises: u16,
    pub ranges: [Vec<ComboWeight>; 2],
    pub betting: BettingRules,
    pub payoff: PayoffRules,
}

#[derive(Clone, Debug)]
pub struct ValidatedGame {
    pub spec: GameSpec,
    pub key: String,
    pub compatible_mass: f64,
}

pub(crate) fn digest(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

pub(crate) fn unique_cards(cards: &[u8]) -> bool {
    let mut mask = 0u64;
    for &c in cards {
        if c >= 52 || mask & (1u64 << c) != 0 {
            return false;
        }
        mask |= 1u64 << c;
    }
    true
}

impl GameSpec {
    pub fn validate(mut self) -> Result<ValidatedGame, CoreError> {
        if self.schema_version != 1 {
            return Err(invalid("schema", "unsupported game schema"));
        }
        if !(1..=1_000_000).contains(&self.units_per_bb)
            || !(3..=5).contains(&self.board.len())
            || !unique_cards(&self.board)
        {
            return Err(invalid(
                "cards-or-units",
                "require unique flop/turn/river cards and explicit chip units",
            ));
        }
        if self.to_act > 1
            || self.acted[self.to_act as usize] && self.street_bets[0] == self.street_bets[1]
            || self.acted == [true, true] && self.street_bets[0] == self.street_bets[1]
        {
            return Err(invalid(
                "root",
                "invalid actor or already closed betting round",
            ));
        }
        let amounts = [
            self.pot_before_street,
            self.stacks[0],
            self.stacks[1],
            self.street_bets[0],
            self.street_bets[1],
        ];
        let total = amounts.into_iter().try_fold(0u64, |s, n| s.checked_add(n));
        if total.is_none_or(|n| n > MAX_CHIPS)
            || self.pot_before_street == 0
            || self.last_full_raise == 0
            || self.last_full_raise > MAX_CHIPS
        {
            return Err(invalid(
                "money",
                "chip amounts must have positive pot/raise and JSON-safe totals",
            ));
        }
        self.betting.validate()?;
        if self.last_full_raise < self.betting.min_bet
            || self.betting.max_raises.is_some_and(|max| self.raises > max)
            || self.stacks[self.to_act as usize] == 0
        {
            return Err(invalid(
                "root",
                "invalid last full raise, raise count or all-in actor",
            ));
        }
        let p = self.to_act as usize;
        let high = self.street_bets[0].max(self.street_bets[1]);
        // A short effective wager can exhaust the caller rather than the bettor.
        // Both cases are valid even when the caller's earlier check stays recorded.
        let effective_all_in =
            self.stacks[1 - p] == 0 || self.stacks[p] <= high - self.street_bets[p];
        let low = self.street_bets[0].min(self.street_bets[1]);
        let increment = high - low;
        // In heads-up play an outstanding opening bet has no earlier live
        // opposing wager. Otherwise the most recent raise is exactly high-low;
        // a short effective all-in retains the preceding full-raise increment.
        if high == 0 && self.raises != 0
            || high > 0
                && low == 0
                && (self.raises != 0 || self.last_full_raise != high.max(self.betting.min_bet))
            || low > 0
                && (self.raises == 0
                    || self.last_full_raise < increment
                    || self.last_full_raise > increment
                        && (!effective_all_in || self.last_full_raise > low))
        {
            return Err(invalid("root", "wagers, raise count and last full increment describe an inconsistent heads-up history"));
        }
        if self.acted[p] && !effective_all_in {
            return Err(invalid("root", "an already-acted player can face a non-reopening wager only at an effective all-in"));
        }
        if high > 0 && (self.street_bets[0] == self.street_bets[1] || !self.acted[1 - p])
            || high == 0 && self.last_full_raise != self.betting.min_bet
            || high > 0 && self.last_full_raise > high && !effective_all_in
        {
            return Err(invalid(
                "root",
                "current wagers and full-raise history do not describe an open postflop round",
            ));
        }
        if self.street_bets[p] > self.street_bets[1 - p]
            || self.stacks[1 - p] == 0 && self.street_bets[p] >= self.street_bets[1 - p]
        {
            return Err(invalid(
                "root",
                "actor cannot owe negative chips or act against a matched all-in",
            ));
        }
        if self.street_bets == [0, 0]
            && (self.to_act == 0 && self.acted[1] || self.to_act == 1 && !self.acted[0])
        {
            return Err(invalid(
                "root",
                "fresh street starts OOP; IP requires an observed OOP check",
            ));
        }
        self.board[..3].sort_unstable();
        let combos = all_combos();
        for range in &mut self.ranges {
            if range.len() > 1326 {
                return Err(invalid("range", "more than 1326 exact combinations"));
            }
            range.sort_by_key(|r| r.combo_key);
            for (i, row) in range.iter().enumerate() {
                if row.combo_key >= 1326
                    || !row.weight.is_finite()
                    || row.weight < 0.0
                    || i > 0 && range[i - 1].combo_key == row.combo_key
                {
                    return Err(invalid(
                        "range",
                        "invalid/duplicate exact-combo key or weight",
                    ));
                }
            }
            range.retain(|r| {
                r.weight > 0.0
                    && !combos[r.combo_key as usize]
                        .cards()
                        .iter()
                        .any(|c| self.board.contains(c))
            });
            let scale = range.iter().map(|r| r.weight).fold(0.0, f64::max);
            if scale == 0.0 {
                return Err(invalid("range", "no positive board-legal range support"));
            }
            let sum: f64 = range.iter().map(|r| r.weight / scale).sum();
            for row in range {
                row.weight = (row.weight / scale) / sum;
                if row.weight == 0.0 {
                    return Err(invalid(
                        "range-underflow",
                        "positive weight cannot be represented after normalization",
                    ));
                }
            }
        }
        // No dense pair matrix: scalar compatible-mass sum with compensated accumulation.
        let (mut mass, mut correction) = (0.0, 0.0);
        for a in &self.ranges[0] {
            for b in &self.ranges[1] {
                if !combos[a.combo_key as usize].overlaps(combos[b.combo_key as usize]) {
                    let product = a.weight * b.weight;
                    if product == 0.0 {
                        return Err(invalid("range-underflow", "compatible joint prior cannot be represented without dropping positive mass"));
                    }
                    let x = product - correction;
                    let next = mass + x;
                    correction = (next - mass) - x;
                    mass = next;
                }
            }
        }
        if !mass.is_finite() || mass <= 0.0 {
            return Err(invalid(
                "range",
                "no representable compatible private-deal mass",
            ));
        }
        let key =
            digest(&serde_json::to_vec(&self).map_err(|e| invalid("encoding", e.to_string()))?);
        Ok(ValidatedGame {
            spec: self,
            key,
            compatible_mass: mass,
        })
    }
}

impl ValidatedGame {
    pub fn has_compatible_deal(&self, board: &[u8]) -> bool {
        let combos = all_combos();
        self.spec.ranges[0].iter().any(|a| {
            let own = combos[a.combo_key as usize];
            !own.cards().iter().any(|c| board.contains(c))
                && self.spec.ranges[1].iter().any(|b| {
                    let other = combos[b.combo_key as usize];
                    !own.overlaps(other) && !other.cards().iter().any(|c| board.contains(c))
                })
        })
    }
    pub fn root(&self) -> State {
        State::root(&self.spec)
    }
    pub fn starting_pot(&self) -> u64 {
        self.spec.pot_before_street + self.spec.street_bets.iter().sum::<u64>()
    }
    pub fn combo(&self, player: usize, cards: [u8; 2]) -> Result<Combo, CoreError> {
        if player > 1 || !unique_cards(&cards) {
            return Err(invalid("deal", "invalid exact private cards"));
        }
        let combo = Combo::new(cards[0], cards[1]);
        if !self.spec.ranges[player]
            .iter()
            .any(|r| r.combo_key as usize == combo.key())
        {
            return Err(invalid(
                "deal",
                "private cards are outside the declared root support",
            ));
        }
        Ok(combo)
    }
}
