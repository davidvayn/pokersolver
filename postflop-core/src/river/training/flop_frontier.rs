//! Collect independent turn jobs across the flop betting histories before
//! updating any of their ancestors. Every chance node still reduces in its
//! original card order.
use super::{mask_reach, scratch, ActionReaches, Phase, RiverSolve, Training};
use crate::river::layout::SUCCESSOR_CAPTURE_BYTES;

// Two ordinary bets per seat plus the check-through.
const MAX_HISTORIES: usize = 5;
const TURNS: usize = 49;
const MAX_WIDTH: usize = crate::river::kernel::MAX_BATCH_HANDS;
const CONTAINER_ALLOWANCE: usize = 4096;

pub(super) struct FlopBranch {
    pub(super) id: usize,
    own: Vec<f64>,
    opponent: Vec<f64>,
    pub(super) values: Vec<f64>,
}

struct TurnJob<'a> {
    card: u8,
    child: usize,
    own: &'a [f64],
    opponent: &'a [f64],
    value: &'a mut [f64],
    regrets: &'a mut [f64],
    average: &'a mut [f64],
}

// step() drops the captured view rows before training. Bound the short-lived
// job vectors by that same reservation, including both reach copies, all turn
// results and descriptors. A wider private range leaves room for fewer lines.
const fn bytes_per_history(width: usize) -> usize {
    size_of::<FlopBranch>() + TURNS * size_of::<TurnJob>() + (TURNS + 2) * width * size_of::<f64>()
}

const HISTORY_BUDGET: usize = SUCCESSOR_CAPTURE_BYTES - CONTAINER_ALLOWANCE;
const _: () = assert!(3 * bytes_per_history(MAX_WIDTH) <= HISTORY_BUDGET);
const _: () = assert!(MAX_HISTORIES * bytes_per_history(128) <= HISTORY_BUDGET);

impl Training<'_> {
    pub(super) fn train_flop_frontier(
        &mut self,
        p: usize,
        own: &[f64],
        opponent: &[f64],
        value: &mut [f64],
        scratch: &mut [scratch::Frame],
        workers: &mut [scratch::ParallelFrame],
    ) -> bool {
        let width = own.len().max(opponent.len());
        if width > MAX_WIDTH {
            return false;
        }
        // Until collection succeeds, only scratch is touched. A fallback
        // therefore starts from the original rows and never trains twice.
        let history_limit = MAX_HISTORIES.min(HISTORY_BUDGET / bytes_per_history(width));
        let mut branches = Vec::with_capacity(history_limit);
        if !self.collect_flop(0, p, own, opponent, scratch, &mut branches, history_limit)
            || branches.len() < 2
        {
            return false;
        }
        let histories = branches.len();
        let first = &self.nodes[branches[0].id];
        if branches
            .iter()
            .any(|b| self.nodes[b.id].cards != first.cards)
        {
            return false;
        }

        let (game, nodes, hands, context_kernel) =
            (self.game, self.nodes, self.hands, self.context_kernel);
        let (runouts, discount, batch_hand_limit) =
            (self.runouts, self.discount, self.batch_hand_limit);
        let owner_only = self.owner_only;
        let mut jobs = Vec::with_capacity(first.cards.len() * histories);
        {
            let mut position = self.base;
            let mut regrets = &mut *self.regrets;
            let mut average = &mut *self.average;
            for branch in &mut branches {
                let chance = &nodes[branch.id];
                for ((&child, &card), value) in chance
                    .children
                    .iter()
                    .zip(&chance.cards)
                    .zip(branch.values.chunks_exact_mut(own.len()))
                {
                    let n = &nodes[child];
                    let cells = n.end_offset - n.offset;
                    let gap = n.offset - position;
                    let (r, next_regrets) = regrets[gap..].split_at_mut(cells);
                    let (a, next_average) = average[gap..].split_at_mut(cells);
                    regrets = next_regrets;
                    average = next_average;
                    position = n.end_offset;
                    jobs.push(TurnJob {
                        card,
                        child,
                        own: &branch.own,
                        opponent: &branch.opponent,
                        value,
                        regrets: r,
                        average: a,
                    });
                }
            }
            // Adjacent jobs share all final-board kernels for this turn.
            jobs.sort_unstable_by_key(|job| (job.card, job.child));
            let queue = std::sync::Mutex::new(jobs.iter_mut());
            let lanes = workers.len();
            rayon::in_place_scope(|scope| {
                for (lane, worker) in workers.iter_mut().enumerate() {
                    let queue = &queue;
                    let mut run = move || loop {
                        let next = queue.lock().unwrap().next();
                        let Some(job) = next else { break };
                        let n = &nodes[job.child];
                        let kernel = &hands[context_kernel[n.context]];
                        let own = &mut worker.own[..job.own.len()];
                        let opponent = &mut worker.other[..job.opponent.len()];
                        mask_reach(job.own, &kernel.valid[p], own);
                        mask_reach(job.opponent, &kernel.valid[1 - p], opponent);
                        Training {
                            game,
                            nodes,
                            hands,
                            context_kernel,
                            runouts,
                            batch_hand_limit,
                            owner_only,
                            regrets: job.regrets,
                            average: job.average,
                            base: n.offset,
                            discount,
                        }
                        .train_walk(
                            job.child,
                            p,
                            own,
                            opponent,
                            job.value,
                            &mut worker.frames[n.depth..],
                            None,
                            None,
                        );
                    };
                    if lane + 1 == lanes {
                        run();
                    } else {
                        scope.spawn(move |_| run());
                    }
                }
            });
        }
        drop(jobs);
        self.train_walk(
            0,
            p,
            own,
            opponent,
            value,
            scratch,
            Some(workers),
            Some(&branches),
        );
        true
    }

    fn collect_flop(
        &self,
        id: usize,
        p: usize,
        own: &[f64],
        opponent: &[f64],
        scratch: &mut [scratch::Frame],
        branches: &mut Vec<FlopBranch>,
        history_limit: usize,
    ) -> bool {
        if own.iter().all(|w| *w == 0.0) && opponent.iter().all(|w| *w == 0.0) {
            return true;
        }
        let n = &self.nodes[id];
        if n.state.phase == Phase::Chance && n.offset != n.end_offset {
            if branches.len() == history_limit
                || n.state.board.len() != 3
                || n.children.len() != TURNS
            {
                return false;
            }
            let divisor = (48 - n.state.board.len()) as f64;
            branches.push(FlopBranch {
                id,
                own: own.to_vec(),
                opponent: opponent.iter().map(|w| w / divisor).collect(),
                values: vec![0.0; n.children.len() * own.len()],
            });
            return true;
        }
        if n.state.phase != Phase::Decision {
            return true;
        }
        let (frame, tail) = scratch.split_first_mut().expect("bounded flop depth");
        let actor = n.state.to_act.unwrap() as usize;
        let actions = n.children.len();
        let length = actions * self.game.spec.ranges[actor].len();
        let offset = n.offset - self.base;
        let policy = &mut frame.policy[..length];
        RiverSolve::normalize(&self.regrets[offset..offset + length], policy, actions);
        let active = if actor == p { own } else { opponent };
        let mut reaches = ActionReaches::new(
            active,
            policy,
            actions,
            [&mut frame.own, &mut frame.other, &mut frame.masses],
        );
        for (action, &child) in n.children.iter().enumerate() {
            let reach = reaches.get(action);
            let (own, opponent) = if actor == p {
                (reach, opponent)
            } else {
                (own, reach)
            };
            if !self.collect_flop(child, p, own, opponent, tail, branches, history_limit) {
                return false;
            }
        }
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        river::{SolveOptions, TrainingSchedule},
        rules::Size,
        GameSpec,
    };

    #[test]
    fn five_flop_histories_keep_the_serial_policy_and_values() {
        let fixtures: serde_json::Value = serde_json::from_str(include_str!(
            "../../../../data/postflop/dcfr-wide-2026-12-19.json"
        ))
        .unwrap();
        let mut game: GameSpec =
            serde_json::from_value(fixtures["fixtures"]["64"].clone()).unwrap();
        for sizes in &mut game.betting.streets[0].bets {
            sizes.push(Size::Pot {
                basis_points: 15_000,
            });
        }
        // Keep the five histories and full chance support, with fewer later
        // decisions so that comparing both lanes needs less work and memory.
        game.betting.include_all_in = false;
        for street in &mut game.betting.streets[1..] {
            street.bets = [Vec::new(), Vec::new()];
        }
        let snapshot = |threads| {
            rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap()
                .install(|| {
                    let mut solve = RiverSolve::with_schedule(
                        game.clone(),
                        SolveOptions::default(),
                        TrainingSchedule::WideFlopSeeded,
                    )
                    .unwrap();
                    let chances: Vec<_> = solve
                        .nodes
                        .iter()
                        .filter(|n| n.state.board.len() == 3 && n.state.phase == Phase::Chance)
                        .collect();
                    assert_eq!(chances.len(), MAX_HISTORIES);
                    assert!(chances
                        .iter()
                        .all(|n| { n.offset != n.end_offset && n.cards.len() == TURNS }));
                    solve.step(4).unwrap();
                    let mut snapshot = serde_json::to_value(solve.check().unwrap()).unwrap();
                    snapshot
                        .as_object_mut()
                        .unwrap()
                        .remove("estimatedPeakBytes");
                    snapshot
                })
        };
        assert_eq!(snapshot(1), snapshot(3));
    }
}
