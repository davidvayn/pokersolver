use super::{RiverSolve, Snapshot};
use crate::{
    invalid,
    rules::{Action, State},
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
    pub rows: Vec<RiverRow>,
    pub reach_probability: f64,
    pub zero_reach: bool,
    pub terminal_value_bb: Option<[f64; 2]>,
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
        for action in path {
            let n = &self.nodes[id];
            let a = n
                .actions
                .iter()
                .position(|a| a.id == *action)
                .ok_or_else(|| invalid("action", "action path is not in this frozen game"))?;
            let p = n.state.to_act.unwrap() as usize;
            for (h, w) in reach[p].iter_mut().enumerate() {
                *w *= self.frozen[n.offset + h * n.actions.len() + a];
            }
            id = n.children[a];
        }
        let n = &self.nodes[id];
        let mass = self.hands.masses(0, &reach[1]);
        let joint: f64 = reach[0].iter().zip(&mass).map(|(a, b)| a * b).sum();
        let mut rows = Vec::new();
        let mut terminal = None;
        if let Some(p) = n.state.to_act {
            let p = p as usize;
            let masses = self.hands.masses(p, &reach[1 - p]);
            let action_values: Vec<_> = n
                .children
                .iter()
                .map(|&child| self.evaluate(child, p, &reach[1 - p], false))
                .collect();
            for h in 0..reach[p].len() {
                let probabilities = self.frozen
                    [n.offset + h * n.actions.len()..n.offset + (h + 1) * n.actions.len()]
                    .to_vec();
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
        } else if joint > 0.0 {
            terminal = Some(std::array::from_fn(|p| {
                self.evaluate(id, p, &reach[1 - p], false)
                    .iter()
                    .zip(&reach[p])
                    .map(|(v, w)| v * w)
                    .sum::<f64>()
                    / joint
            }));
        }
        Ok(RiverView {
            game_key: self.game.key.clone(),
            strategy_key: snapshot.strategy_key.clone(),
            path: path.to_vec(),
            node_id: id,
            state: n.state.clone(),
            actions: n.state.actions(&self.game.spec.betting),
            rows,
            reach_probability: joint / self.game.compatible_mass,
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
