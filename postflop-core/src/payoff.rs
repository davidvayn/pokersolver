use crate::{
    game::{unique_cards, ValidatedGame},
    invalid,
    rules::{Phase, State},
    CoreError,
};
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "kebab-case", deny_unknown_fields)]
pub enum PayoffRules {
    RakeFree,
}

#[derive(Clone, Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Settlement {
    pub stacks: [u64; 2],
    pub net_chips: [i64; 2],
    pub returned: [u64; 2],
    pub awarded_pot: u64,
    pub winner: Option<u8>,
}

pub fn settle(
    game: &ValidatedGame,
    state: &State,
    holes: Option<[[u8; 2]; 2]>,
) -> Result<Option<Settlement>, CoreError> {
    let winner = match state.phase {
        Phase::Fold => {
            if holes.is_some() {
                return Err(invalid(
                    "deal",
                    "fold settlement does not accept showdown cards",
                ));
            }
            state.winner
        }
        Phase::Showdown => {
            if state.board.len() != 5 {
                return Err(invalid("deal", "showdown requires a complete river board"));
            }
            let Some(holes) = holes else { return Ok(None) };
            game.combo(0, holes[0])?;
            game.combo(1, holes[1])?;
            let mut known = state.board.clone();
            known.extend(holes.concat());
            if !unique_cards(&known) {
                return Err(invalid(
                    "deal",
                    "private cards overlap another hand or the board",
                ));
            }
            let mut hands = [state.board.clone(), state.board.clone()];
            for p in 0..2 {
                hands[p].extend(holes[p]);
            }
            match crate::evaluator::evaluate(&hands[0]).cmp(&crate::evaluator::evaluate(&hands[1]))
            {
                std::cmp::Ordering::Greater => Some(0),
                std::cmp::Ordering::Less => Some(1),
                std::cmp::Ordering::Equal => None,
            }
        }
        _ => {
            if holes.is_some() {
                return Err(invalid(
                    "deal",
                    "showdown cards supplied before a terminal decision",
                ));
            }
            return Ok(None);
        }
    };
    Ok(Some(award(game, state, winner)))
}

/// Pure payout seam shared by exact terminal kernels and dealt-hand settlement.
pub(crate) fn award(game: &ValidatedGame, state: &State, winner: Option<u8>) -> Settlement {
    let mut stacks = state.stacks;
    let matched = state.street_bets[0].min(state.street_bets[1]);
    let returned = state.street_bets.map(|v| v - matched);
    for p in 0..2 {
        stacks[p] += returned[p];
    }
    let pot = state.pot_before_street + 2 * matched;
    match winner {
        Some(p) => stacks[p as usize] += pot,
        None => {
            stacks[0] += pot / 2 + pot % 2;
            stacks[1] += pot / 2;
        }
    }
    let net_chips = std::array::from_fn(|p| stacks[p] as i64 - game.spec.stacks[p] as i64);
    debug_assert_eq!(net_chips.iter().sum::<i64>(), game.starting_pot() as i64);
    Settlement {
        stacks,
        net_chips,
        returned,
        awarded_pot: pot,
        winner,
    }
}
