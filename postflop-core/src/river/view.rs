use super::{RiverSolve, Snapshot};
use crate::{
    invalid,
    rules::{Action, Phase, State},
    CoreError,
};
use serde::Serialize;

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
pub struct RiverRow {
    pub combo_key: u16,
    pub posterior_weight: f64,
    pub probabilities: Vec<f64>,
    pub action_ev_bb: Vec<Option<f64>>,
    pub policy_ev_bb: Option<f64>,
}
#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
pub struct RiverView {
    pub game_key: String,
    pub strategy_key: String,
    pub path: Vec<String>,
    pub node_id: usize,
    pub state: State,
    pub actions: Vec<Action>,
    pub chance_cards: Vec<ChanceCard>,
    pub rows: Vec<RiverRow>,
    pub reach_probability: f64,
    pub zero_reach: bool,
    pub terminal_value_bb: Option<[f64; 2]>,
}
#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ChanceCard {
    pub card: u8,
    pub probability: Option<f64>,
}
impl RiverSolve {
    pub fn view(&self, strategy_key: &str, path: &[String]) -> Result<RiverView, CoreError> {
        let snapshot = self
            .snapshot
            .as_ref()
            .ok_or_else(|| invalid("unfinished", "freeze and qualify the average policy first"))?;
        if !snapshot.quality.qualified {
            return Err(invalid(
                "unfinished",
                "requested NashConv has not passed; no qualified strategy is served",
            ));
        }
        if strategy_key != snapshot.strategy_key {
            return Err(invalid(
                "strategy-key",
                "requested frozen strategy identity is not current",
            ));
        }
        if path.len() > 128 {
            return Err(invalid("path", "river path exceeds explicit depth bound"));
        }
        let mut reach = [self.priors(0), self.priors(1)];
        let mut id = 0;
        let mut chance_factor = 1.0;
        for action in path {
            let n = &self.nodes[id];
            if n.state.phase == Phase::Chance {
                let a = n
                    .cards
                    .iter()
                    .position(|c| *action == format!("card:{c}"))
                    .ok_or_else(|| invalid("card", "card path is not in this frozen game"))?;
                id = n.children[a];
                let kernel = self.kernel(self.nodes[id].context);
                for p in 0..2 {
                    for (h, w) in reach[p].iter_mut().enumerate() {
                        if !kernel.valid[p][h] {
                            *w = 0.0;
                        }
                    }
                }
                chance_factor /= (48 - n.state.board.len()) as f64;
                continue;
            }
            let a = n
                .actions
                .iter()
                .position(|a| a.id == *action)
                .ok_or_else(|| invalid("action", "action path is not in this frozen game"))?;
            let p = n.state.to_act.unwrap() as usize;
            let policy = self.average_policy(id);
            for (h, w) in reach[p].iter_mut().enumerate() {
                *w *= policy[h * n.actions.len() + a];
            }
            id = n.children[a];
        }
        let n = &self.nodes[id];
        let kernel = self.kernel(n.context);
        let mass = kernel.masses(0, &reach[1]);
        let joint: f64 = reach[0].iter().zip(&mass).map(|(a, b)| a * b).sum();
        let mut rows = Vec::new();
        let mut terminal = None;
        if let Some(p) = n.state.to_act {
            let p = p as usize;
            let policy = self.average_policy(id);
            let masses = kernel.masses(p, &reach[1 - p]);
            // Qualification captured profile numerators at these exact
            // ordered nodes. The view still computes its own posterior masses
            // and never uses the qualification walk's best-response values.
            let computed;
            let action_values = match self
                .profile_action_values
                .iter()
                .find(|entry| entry.node_id == id)
            {
                Some(entry) => &entry.values,
                None => {
                    computed = n
                        .children
                        .iter()
                        .map(|&child| self.evaluate(child, p, &reach[1 - p]))
                        .collect::<Vec<_>>();
                    &computed
                }
            };
            for h in 0..reach[p].len() {
                if !kernel.valid[p][h] {
                    continue;
                }
                let probabilities = policy[h * n.actions.len()..(h + 1) * n.actions.len()].to_vec();
                let ev: Vec<_> = action_values
                    .iter()
                    .map(|v| {
                        if masses[h] > 0.0 {
                            Some(v[h] / masses[h])
                        } else {
                            None
                        }
                    })
                    .collect();
                let value = if masses[h] > 0.0 {
                    Some(
                        ev.iter()
                            .zip(&probabilities)
                            .map(|(v, p)| v.unwrap() * p)
                            .sum(),
                    )
                } else {
                    None
                };
                rows.push(RiverRow {
                    combo_key: self.game.spec.ranges[p][h].combo_key,
                    posterior_weight: if joint > 0.0 {
                        reach[p][h] * masses[h] / joint
                    } else {
                        0.0
                    },
                    probabilities,
                    action_ev_bb: ev,
                    policy_ev_bb: value,
                });
            }
        } else if joint > 0.0 && n.state.phase != Phase::Chance {
            terminal = Some(std::array::from_fn(|p| {
                self.evaluate(id, p, &reach[1 - p])
                    .iter()
                    .zip(&reach[p])
                    .map(|(v, w)| v * w)
                    .sum::<f64>()
                    / joint
            }));
        }
        let chance_cards = n
            .cards
            .iter()
            .zip(&n.children)
            .map(|(&card, &child)| {
                let next = self.kernel(self.nodes[child].context);
                let other: Vec<_> = reach[1]
                    .iter()
                    .enumerate()
                    .map(|(h, w)| if next.valid[1][h] { *w } else { 0.0 })
                    .collect();
                let masses = next.masses(0, &other);
                let compatible: f64 = reach[0].iter().zip(masses).map(|(a, b)| a * b).sum();
                ChanceCard {
                    card,
                    probability: if joint > 0.0 {
                        Some(compatible / ((48 - n.state.board.len()) as f64 * joint))
                    } else {
                        None
                    },
                }
            })
            .collect();
        Ok(RiverView {
            game_key: self.game.key.clone(),
            strategy_key: snapshot.strategy_key.clone(),
            path: path.to_vec(),
            node_id: id,
            state: self.node_state(id),
            actions: n.state.actions(&self.game.spec.betting),
            chance_cards,
            rows,
            reach_probability: joint * chance_factor / self.game.compatible_mass,
            zero_reach: joint == 0.0,
            terminal_value_bb: terminal,
        })
    }
    pub fn qualified_snapshot(&self) -> Result<&Snapshot, CoreError> {
        self.snapshot
            .as_ref()
            .filter(|s| s.quality.qualified)
            .ok_or_else(|| invalid("unfinished", "requested quality is not qualified"))
    }
}
