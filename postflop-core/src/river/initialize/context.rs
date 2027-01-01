//! Public betting history and board-conditioned range features for the prior.
use super::{Node, Strength};
use crate::rules::Phase;

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(super) struct Wager {
    pub seat: u8,
    pub ratio: f64,
    // 0 absent, 1 bet, 2 raise, 3 all-in bet, 4 all-in raise.
    pub kind: u8,
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(super) struct History {
    pub first_wager: [Wager; 3],
    pub last_wager: [Wager; 3],
    pub wager_count: [u16; 3],
    // 0 absent, 1 check, 2 call, 3 fold, 4 bet, 5 raise, 6 all-in bet, 7 all-in raise.
    pub last_action: [u8; 3],
    pub arrival: [Option<u8>; 2],
}

impl History {
    pub(super) fn child(mut self, node: &Node, action_index: usize) -> Self {
        let street = node.state.board.len() - 3;
        if node.state.phase == Phase::Chance {
            self.arrival[street] = Some(node.cards[action_index]);
            return self;
        }

        let action = &node.actions[action_index];
        let (last_action, wager_kind) = match (action.kind, action.all_in) {
            ("check", _) => (1, 0),
            ("call", _) => (2, 0),
            ("fold", _) => (3, 0),
            ("bet", false) => (4, 1),
            ("raise", false) => (5, 2),
            ("bet", true) => (6, 3),
            ("raise", true) => (7, 4),
            _ => unreachable!("unknown betting action"),
        };
        self.last_action[street] = last_action;
        if let Some(target) = action.target {
            let seat = node.state.to_act.unwrap();
            let amount = target - node.state.street_bets[usize::from(seat)];
            let wager = Wager {
                seat,
                ratio: amount as f64 / node.state.pot() as f64,
                kind: wager_kind,
            };
            if self.wager_count[street] == 0 {
                self.first_wager[street] = wager;
            }
            self.last_wager[street] = wager;
            self.wager_count[street] = self.wager_count[street].saturating_add(1);
        }
        self
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct SeatStats {
    pub equity: f64,
    pub percentile: f64,
    pub equity_delta: f64,
    pub percentile_delta: f64,
    pub mass_fraction: f64,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct RangeStats {
    pub seats: [SeatStats; 2],
}

impl RangeStats {
    pub(super) fn new(strengths: &[Strength; 2], reach: [&[f64]; 2]) -> Self {
        let seats = std::array::from_fn(|p| {
            let strength = &strengths[p];
            debug_assert_eq!(reach[p].len(), strength.mass.len());
            let mut total = 0.0;
            let mut equity = 0.0;
            let mut percentile = 0.0;
            // Each board strength row already excludes public blockers and
            // weights its available opposing prior. Apply own realization
            // reach to summarize the new range relative to that same board.
            for (i, &own) in reach[p].iter().enumerate() {
                let mass = own * strength.mass[i];
                total += mass;
                equity += mass * strength.equity[i];
                percentile += mass * strength.percentile[i];
            }
            if total == 0.0 {
                return SeatStats {
                    equity: strength.prior_equity,
                    percentile: 0.5,
                    equity_delta: 0.0,
                    percentile_delta: 0.0,
                    mass_fraction: 0.0,
                };
            }

            let equity = equity / total;
            let percentile = percentile / total;
            SeatStats {
                equity,
                percentile,
                equity_delta: equity - strength.prior_equity,
                // Weighted midranks have prior mean 1/2, including tied groups.
                percentile_delta: percentile - 0.5,
                mass_fraction: (total / strength.prior_joint_mass).min(1.0),
            }
        });
        Self { seats }
    }
}

/// On the river the kernel can reprice every hand against the opponent's
/// realized range in one sweep. The other streets use the existing complete
/// runout equities and both public range summaries. Keep a defined prior
/// when a teacher never reaches this particular holding on this line.
pub(super) fn line_equity<'a>(
    hands: &super::Hands,
    strength: &'a Strength,
    actor: usize,
    opponent: &[f64],
    river: bool,
    equity: &'a mut [f64],
    masses: &mut [f64],
) -> &'a [f64] {
    if !river {
        hands.masses_into(actor, opponent, masses);
        return &strength.equity;
    }
    // values_into can return immediately with no support. Buffers are shared
    // between siblings, so no previous mass may survive this call.
    masses.fill(0.0);
    hands.values_into(actor, opponent, [0.0, 0.5, 1.0], true, equity, masses);
    for (i, value) in equity.iter_mut().enumerate() {
        *value = if masses[i] > 0.0 {
            (*value / masses[i]).clamp(0.0, 1.0)
        } else {
            strength.equity[i]
        };
    }
    equity
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{river::RiverSolve, rules::Size, GameSpec};

    #[test]
    fn river_reprices_the_hand_after_a_bet_and_clears_stale_blocker_mass() {
        let fixtures: serde_json::Value =
            serde_json::from_str(include_str!("../../../../data/postflop/reference-v1.json"))
                .unwrap();
        let mut game = fixtures["fixtures"][0]["game"].clone();
        // 2c 3d 4h 5s 7c. AcAs beats KcKd, loses to 6c9s and blocks AcAd.
        game["ranges"] = serde_json::json!([
            [{"comboKey":1323,"weight":1}],
            [{"comboKey":481,"weight":1},{"comboKey":1034,"weight":1},{"comboKey":1224,"weight":1}]
        ]);
        let solve =
            RiverSolve::new(serde_json::from_value(game).unwrap(), Default::default()).unwrap();
        let mut strength = Strength::new(1);
        strength.equity[0] = 0.5;
        let (mut equity, mut mass) = ([0.0], [0.0]);
        for (weights, expected, available) in [
            ([0.25, 0.75, 1.0], 0.75, 1.0),
            ([0.5, 0.0, 0.0], 0.0, 0.5),
            ([0.0, 0.25, 0.5], 1.0, 0.25),
            ([0.0, 0.0, 1.0], 0.5, 0.0),
            ([0.0; 3], 0.5, 0.0),
        ] {
            let actual = line_equity(
                solve.kernel(0),
                &strength,
                0,
                &weights,
                true,
                &mut equity,
                &mut mass,
            );
            assert_eq!(actual, &[expected]);
            assert_eq!(mass, [available]);
        }
    }

    #[test]
    fn conditions_each_seat_on_its_own_reach_and_excludes_blocked_hands() {
        let board_strength = || {
            let mut value = Strength {
                equity: vec![0.125, 0.75, 0.0],
                mass: vec![0.5, 1.0, 0.0],
                percentile: vec![0.0; 3],
                ..Strength::new(0)
            };
            value.finish(&[0.5, 0.25, 0.25], &mut [0, 1, 2]);
            value
        };
        let strengths = [board_strength(), board_strength()];
        let stats = RangeStats::new(&strengths, [&[0.125, 0.25, 0.25], &[0.5, 0.0, 0.25]]);
        let [oop, ip] = stats.seats;
        assert!((oop.equity - 0.65).abs() < 1e-12);
        assert!((oop.percentile - 0.65).abs() < 1e-12);
        assert!((oop.equity_delta - 0.15).abs() < 1e-12);
        assert!((oop.percentile_delta - 0.15).abs() < 1e-12);
        assert_eq!(oop.mass_fraction, 0.625);
        assert_eq!(ip.equity, 0.25);
        assert_eq!(ip.percentile, 0.25);
        assert_eq!(ip.mass_fraction, 0.5);

        let no_mass = RangeStats::new(&strengths, [&[0.0, 0.0, 0.25]; 2]);
        assert_eq!(no_mass.seats[0].equity, 0.5);
        assert_eq!(no_mass.seats[0].equity_delta, 0.0);
        assert_eq!(no_mass.seats[0].mass_fraction, 0.0);
    }

    #[test]
    fn carries_open_raise_and_call_through_ordered_chance_history() {
        let fixtures: serde_json::Value =
            serde_json::from_str(include_str!("../../../../data/postflop/reference-v1.json"))
                .unwrap();
        let mut game: GameSpec =
            serde_json::from_value(fixtures["fixtures"][0]["game"].clone()).unwrap();
        game.board.truncate(3);
        game.betting.include_all_in = false;
        game.betting.max_raises = Some(1);
        for street in &mut game.betting.streets {
            street.bets = [vec![], vec![]];
            street.raises = [vec![], vec![]];
        }
        game.betting.streets[0].bets[0] = vec![Size::To { chips: 5000 }];
        game.betting.streets[0].raises[1] = vec![Size::To { chips: 15000 }];
        let solve = RiverSolve::new(game, Default::default()).unwrap();

        let mut id = 0;
        let mut history = History::default();
        for kind in ["bet", "raise", "call"] {
            let node = &solve.nodes[id];
            let action = node.actions.iter().position(|a| a.kind == kind).unwrap();
            history = history.child(node, action);
            id = node.children[action];
        }
        let first_wager = Wager {
            seat: 0,
            ratio: 0.5,
            kind: 1,
        };
        let last_wager = Wager {
            seat: 1,
            ratio: 1.0,
            kind: 2,
        };
        assert_eq!(history.first_wager[0], first_wager);
        assert_eq!(history.last_wager[0], last_wager);
        assert_eq!(history.last_action, [2, 0, 0]);
        assert_eq!(history.wager_count, [2, 0, 0]);

        let turn = &solve.nodes[id];
        history = history.child(turn, 1);
        id = turn.children[1];
        for _ in 0..2 {
            let node = &solve.nodes[id];
            history = history.child(node, 0);
            id = node.children[0];
        }
        let river = &solve.nodes[id];
        history = history.child(river, 0);
        assert_eq!(history.arrival, [Some(turn.cards[1]), Some(river.cards[0])]);
        assert_eq!(history.first_wager[0], first_wager);
        assert_eq!(history.last_wager[0], last_wager);
        assert_eq!(history.last_action, [2, 1, 0]);
    }
}
