//! Shared betting geometry, distinct perfect-recall policy nodes. Geometry is
//! card-independent; its dummy board must never be used for values or views.
use crate::{
    game::ValidatedGame,
    payoff,
    rules::{Action, Phase, State},
    CoreError,
};
use std::{collections::HashMap, ops::Deref, sync::Arc};

pub(super) struct Shape {
    pub regret_weights: Box<[f64]>,
    pub depth: usize,
    pub state: State,
    pub actions: Vec<Action>,
    pub payoffs: [[f64; 3]; 2],
    pub(super) children: Vec<Arc<Shape>>,
    pub river_block: bool,
}
pub(super) struct Node {
    shape: Arc<Shape>,
    pub children: Vec<usize>,
    pub offset: usize,
    pub end_offset: usize,
    pub context: usize,
    pub cards: Vec<u8>,
}
#[cfg(test)]
impl Node {
    pub(super) fn disable_river_block_for_test(&mut self) {
        Arc::get_mut(&mut self.shape).unwrap().river_block = false;
    }
}
impl Deref for Node {
    type Target = Shape;
    fn deref(&self) -> &Shape {
        &self.shape
    }
}

pub(super) fn build(
    g: &ValidatedGame,
    capacity: usize,
    schedule: super::TrainingSchedule,
) -> Result<(Vec<Node>, Vec<Vec<u8>>, usize), CoreError> {
    fn geometry(
        g: &ValidatedGame,
        s: State,
        depth: usize,
        schedule: super::TrainingSchedule,
    ) -> Result<Arc<Shape>, CoreError> {
        let actions = s.actions(&g.spec.betting);
        let mut payoffs = [[0.0; 3]; 2];
        if matches!(s.phase, Phase::Fold | Phase::Showdown) {
            for (k, winner) in [Some(1), None, Some(0)].into_iter().enumerate() {
                let actual = if s.phase == Phase::Fold {
                    s.winner
                } else {
                    winner
                };
                let settled = payoff::award(g, &s, actual);
                for p in 0..2 {
                    payoffs[p][if p == 0 { k } else { 2 - k }] =
                        settled.net_chips[p] as f64 / g.spec.units_per_bb as f64;
                }
            }
        }
        let mut children = Vec::new();
        for a in &actions {
            children.push(geometry(
                g,
                s.play(&a.id, &g.spec.betting)?,
                depth + 1,
                schedule,
            )?);
        }
        if s.phase == Phase::Chance {
            let card = (0..52u8)
                .find(|c| !s.board.contains(c))
                .expect("incomplete public board");
            children.push(geometry(
                g,
                s.deal(card, &g.spec.betting)?,
                depth + 1,
                schedule,
            )?);
        }
        // Scale regret increments for volatile wagers, never chip payoffs,
        // reach or the best-response calculation. Fixed positive weights
        // preserve the sign of each action's cumulative regret.
        let priority_river =
            schedule == super::TrainingSchedule::WideFlopPriority && s.board.len() == 5;
        let regret_weights = actions
            .iter()
            .map(|a| match (schedule.is_weighted(), a.kind) {
                (true, "bet" | "raise") => {
                    let ratio = a.target.unwrap() as f64 / s.pot() as f64;
                    let weight = (1.0 + ratio).sqrt().recip();
                    // Dampen very large river wagers and learn their defenses
                    // faster. Both players still face the actual chip risk.
                    if priority_river && ratio > 8.0 {
                        0.5 * weight
                    } else {
                        weight
                    }
                }
                // Ordinary calls can learn faster than responses to very
                // large bets. The pot here already includes the wager.
                (true, "call")
                    if schedule.is_batched()
                        && (s.street_bets[0].max(s.street_bets[1]) as u128) * 4
                            < u128::from(s.pot()) * 3 =>
                {
                    0.5
                }
                (true, "call") if priority_river => 0.25,
                (true, "call") => 0.125,
                _ => 1.0,
            })
            .collect();
        let river_block = super::training::supports_river_block(&s, &actions, &children);
        Ok(Arc::new(Shape {
            river_block,
            regret_weights,
            depth,
            state: s,
            actions,
            payoffs,
            children,
        }))
    }
    struct Builder<'a> {
        game: &'a ValidatedGame,
        nodes: Vec<Node>,
        boards: Vec<Vec<u8>>,
        contexts: HashMap<Vec<u8>, usize>,
        cells: usize,
    }
    impl Builder<'_> {
        fn expand(&mut self, shape: Arc<Shape>, board: Vec<u8>) -> Result<usize, CoreError> {
            let context = if let Some(&id) = self.contexts.get(&board) {
                id
            } else {
                let id = self.boards.len();
                self.boards.push(board.clone());
                self.contexts.insert(board.clone(), id);
                id
            };
            let id = self.nodes.len();
            let offset = self.cells;
            if let Some(p) = shape.state.to_act {
                self.cells += shape.actions.len() * self.game.spec.ranges[p as usize].len();
            }
            self.nodes.push(Node {
                shape: shape.clone(),
                children: vec![],
                offset,
                end_offset: offset,
                context,
                cards: vec![],
            });
            let mut children = Vec::new();
            if shape.state.phase == Phase::Chance {
                for card in 0..52u8 {
                    if board.contains(&card) {
                        continue;
                    }
                    let mut next = board.clone();
                    next.push(card);
                    if !self.game.has_compatible_deal(&next) {
                        continue;
                    }
                    self.nodes[id].cards.push(card);
                    children.push(self.expand(shape.children[0].clone(), next)?);
                }
            } else {
                for child in &shape.children {
                    children.push(self.expand(child.clone(), board.clone())?);
                }
            }
            self.nodes[id].children = children;
            self.nodes[id].end_offset = self.cells;
            Ok(id)
        }
    }
    let root = geometry(g, g.root(), 0, schedule)?;
    let mut nodes = Vec::new();
    nodes
        .try_reserve_exact(capacity)
        .map_err(|_| crate::invalid("allocation", "unable to reserve bounded public nodes"))?;
    let mut b = Builder {
        game: g,
        nodes,
        boards: vec![],
        contexts: HashMap::new(),
        cells: 0,
    };
    b.expand(root, g.spec.board.clone())?;
    Ok((b.nodes, b.boards, b.cells))
}
