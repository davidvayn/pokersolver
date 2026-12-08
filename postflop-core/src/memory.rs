//! Bounded structural projection. This is not a resident-memory guarantee or an
//! authorization to allocate a tree; M1 does not allocate policy/regret tables.
use crate::{
    game::ValidatedGame,
    rules::{Phase, State},
};
use serde::Serialize;

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct MemoryPlan {
    // Implementation-only upper bounds for the actual retained-row f64 solver.
    // The public M1 census remains a proposed-layout projection, not permission
    // to allocate or a claim about the current solving representation.
    #[serde(skip)]
    pub(crate) retained_cells: u64,
    #[serde(skip)]
    pub(crate) widths: Vec<usize>,
    #[serde(skip)]
    pub(crate) chance_widths: Vec<usize>,
    pub layout: &'static str,
    pub complete: bool,
    pub visited_histories: u64,
    pub tree_nodes: u64,
    pub decision_nodes: u64,
    pub combo_action_cells: u64,
    pub regret_average_bytes: u64,
    pub frozen_policy_bytes: u64,
    pub action_ev_bytes: u64,
    pub metadata_bytes: u64,
    pub scratch_bytes: u64,
    pub estimated_peak_bytes: Option<u64>,
    pub soft_goal_bytes: u64,
    pub exceeds_soft_goal: Option<bool>,
    pub allocation_authorized: bool,
}

fn falling(n: u64, k: usize) -> Option<u64> {
    (0..k).try_fold(1u64, |p, i| p.checked_mul(n.checked_sub(i as u64)?))
}

pub fn estimate(game: &ValidatedGame) -> MemoryPlan {
    let mut plan = MemoryPlan {
        retained_cells: 0,
        widths: Vec::new(),
        chance_widths: Vec::new(),
        layout: "flat-f64-regret-average-f32-policy-ev-v1-projection",
        complete: true,
        visited_histories: 0,
        tree_nodes: 0,
        decision_nodes: 0,
        combo_action_cells: 0,
        regret_average_bytes: 0,
        frozen_policy_bytes: 0,
        action_ev_bytes: 0,
        metadata_bytes: 0,
        scratch_bytes: 0,
        estimated_peak_bytes: None,
        soft_goal_bytes: 2_000_000_000,
        exceeds_soft_goal: None,
        allocation_authorized: false,
    };
    fn walk(g: &ValidatedGame, s: State, p: &mut MemoryPlan, depth: usize) -> Option<()> {
        if p.visited_histories >= 100_000 || depth > 128 {
            return None;
        }
        p.visited_histories += 1;
        if p.widths.len() <= depth {
            p.widths.push(1);
            p.chance_widths.push(1);
        }
        let drawn = s.board.len() - g.spec.board.len();
        let copies = falling((52 - g.spec.board.len()) as u64, drawn)?;
        p.tree_nodes = p.tree_nodes.checked_add(copies)?;
        match s.phase {
            Phase::Decision => {
                let actions = s.actions(&g.spec.betting);
                let actor = s.to_act? as usize;
                p.widths[depth] = p.widths[depth].max(actions.len());
                p.retained_cells = p.retained_cells.checked_add(
                    copies
                        .checked_mul(g.spec.ranges[actor].len() as u64)?
                        .checked_mul(actions.len() as u64)?,
                )?;
                p.decision_nodes = p.decision_nodes.checked_add(copies)?;
                let legal_rows = (g.spec.ranges[actor].len() as u64)
                    .checked_mul(falling((50 - g.spec.board.len()) as u64, drawn)?)?;
                let cells = legal_rows.checked_mul(actions.len() as u64)?;
                p.combo_action_cells = p.combo_action_cells.checked_add(cells)?;
                for a in actions {
                    walk(g, s.play(&a.id, &g.spec.betting).ok()?, p, depth + 1)?;
                }
            }
            Phase::Chance => {
                p.chance_widths[depth] = p.chance_widths[depth].max(52 - s.board.len());
                // Betting is card-independent. Enumerate one structural suffix
                // and count all ordered public copies; never train this dummy card.
                let card = (0..52u8).find(|c| !s.board.contains(c))?;
                walk(g, s.deal(card, &g.spec.betting).ok()?, p, depth + 1)?;
            }
            _ => {}
        }
        Some(())
    }
    plan.complete = walk(game, game.root(), &mut plan, 0).is_some();
    let calculated = (|| {
        plan.regret_average_bytes = plan.combo_action_cells.checked_mul(16)?;
        plan.frozen_policy_bytes = plan.combo_action_cells.checked_mul(4)?;
        plan.action_ev_bytes = plan.combo_action_cells.checked_mul(4)?;
        // Fixed proposed layout allowances, not native pointer-size claims.
        plan.metadata_bytes = plan.tree_nodes.checked_mul(128)?;
        let support = game.spec.ranges.iter().map(|r| r.len() as u64).sum::<u64>();
        plan.scratch_bytes = support
            .checked_mul(8 * 16)?
            .checked_add(MAX_INPUT_SCRATCH)?;
        [
            plan.regret_average_bytes,
            plan.frozen_policy_bytes,
            plan.action_ev_bytes,
            plan.metadata_bytes,
            plan.scratch_bytes,
        ]
        .into_iter()
        .try_fold(0u64, |a, b| a.checked_add(b))
    })();
    if calculated.is_none() {
        plan.complete = false;
    }
    // A truncated census cannot assert that a game fits a memory budget.
    plan.estimated_peak_bytes = calculated.filter(|_| plan.complete);
    plan.exceeds_soft_goal = plan.estimated_peak_bytes.map(|n| n > plan.soft_goal_bytes);
    plan
}
const MAX_INPUT_SCRATCH: u64 = 4 * crate::game::MAX_REQUEST_BYTES as u64;
