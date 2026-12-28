//! One ordered queue across the flop histories. A job owns one turn card
//! and all its river subtrees. Only the scheduling order depends on sampled
//! deviation gains. The full walks and public-card reductions are unchanged.

use super::{
    compact, layout, mask_reach, scratch, ActionReaches, Phase, RiverSolve, Staging, Tables, Walk,
};

const TURNS: usize = 49;
const HISTORIES: usize = 3;
const CAP: usize = TURNS * HISTORIES;
const HANDS: usize = crate::river::kernel::MAX_FULL_BATCH_HANDS;

pub(super) struct Order {
    gains: Vec<f64>,
    first: usize,
}

impl Default for Order {
    fn default() -> Self {
        Self {
            gains: vec![0.0; CAP],
            first: 0,
        }
    }
}

pub(super) struct Branch {
    pub id: usize,
    end: usize,
    own: Vec<f64>,
    opponent: Vec<f64>,
    pub values: Vec<f64>,
}

struct Job<'a> {
    child: usize,
    end: usize,
    own: &'a [f64],
    opponent: &'a [f64],
    value: &'a mut [f64],
    tables: Tables<'a>,
    gain: &'a mut f64,
}

const _: () = assert!(
    HISTORIES * (size_of::<Branch>() + (2 + TURNS) * HANDS * 8)
        + CAP * (size_of::<Job>() + 8)
        + size_of::<Order>()
        + 4096
        <= layout::COMPACT_CHANCE_JOBS_BYTES as usize
);

impl Walk<'_> {
    pub(super) fn dispatch(
        &self,
        order: &mut Order,
        own: &[f64],
        opponent: &[f64],
        tables: &mut Tables,
        stage: &mut Staging,
        scratch: &mut [scratch::Frame],
        workers: &mut [scratch::ParallelFrame],
        lanes: &mut [Staging],
    ) -> Option<Vec<Branch>> {
        if workers.is_empty() || own.len().max(opponent.len()) > HANDS {
            return None;
        }
        // No policy writes before the fallback decision. Keep all histories
        // even when the player's current reach happens to be zero.
        let mut branches = Vec::with_capacity(HISTORIES);
        if !self.collect(
            0,
            self.nodes.len(),
            own,
            opponent,
            tables,
            stage,
            scratch,
            &mut branches,
        ) || branches.len() < 2
        {
            return None;
        }
        let mut jobs = Vec::with_capacity(CAP);
        let mut gains = order.gains.iter_mut();
        let mut position = 0;
        let mut first = 0;
        let mut regrets = &mut *tables.regrets;
        let mut average = &mut *tables.average;
        let mut scales = &mut *tables.scales;
        for branch in &mut branches {
            let ids = &self.nodes[branch.id].children;
            for ((i, &child), value) in ids
                .iter()
                .enumerate()
                .zip(branch.values.chunks_exact_mut(own.len()))
            {
                let n = &self.nodes[child];
                let end = ids.get(i + 1).copied().unwrap_or(branch.end);
                let cells = n.end_offset - n.offset;
                let gap = n.offset - position;
                let (r, rest) = regrets[gap..].split_at_mut(cells);
                regrets = rest;
                let (a, rest) = average[gap..].split_at_mut(cells);
                average = rest;
                let (s, rest) = scales[child - first..].split_at_mut(end - child);
                scales = rest;
                first = end;
                position = n.end_offset;
                jobs.push(Job {
                    child,
                    end,
                    own: &branch.own,
                    opponent: &branch.opponent,
                    value,
                    gain: gains.next().expect("bounded job count"),
                    tables: Tables {
                        regrets: r,
                        average: a,
                        scales: s,
                        base: n.offset,
                        first: child,
                        sample: Some(order.first),
                        gain: 0.0,
                    },
                });
            }
        }
        if self.p == 1 {
            order.first = (order.first + 1) % 16;
        }
        jobs.sort_unstable_by(|a, b| b.gain.total_cmp(a.gain).then(a.child.cmp(&b.child)));
        let queue = std::sync::Mutex::new(jobs.iter_mut());
        let count = workers.len();
        rayon::in_place_scope(|scope| {
            for (i, (worker, stage)) in workers.iter_mut().zip(lanes).enumerate() {
                let queue = &queue;
                let mut run = move || loop {
                    let job = queue.lock().unwrap().next();
                    let Some(job) = job else { break };
                    let n = &self.nodes[job.child];
                    let k = self.kernel(n);
                    let mine = &mut worker.own[..job.own.len()];
                    let other = &mut worker.other[..job.opponent.len()];
                    mask_reach(job.own, &k.valid[self.p], mine);
                    mask_reach(job.opponent, &k.valid[1 - self.p], other);
                    self.visit(
                        job.child,
                        job.end,
                        mine,
                        other,
                        job.value,
                        &mut job.tables,
                        stage,
                        &mut worker.frames[n.depth..],
                        &mut [],
                        &mut [],
                    );
                    // Smooth the alternating seats' estimates. This is only a
                    // scheduling hint, never a stopping or pruning criterion.
                    *job.gain = 0.75 * *job.gain + 0.25 * job.tables.gain;
                };
                if i + 1 == count {
                    run()
                } else {
                    scope.spawn(move |_| run());
                }
            }
        });
        drop(jobs);
        Some(branches)
    }

    fn collect(
        &self,
        id: usize,
        end: usize,
        own: &[f64],
        opponent: &[f64],
        tables: &Tables,
        stage: &mut Staging,
        scratch: &mut [scratch::Frame],
        branches: &mut Vec<Branch>,
    ) -> bool {
        let n = &self.nodes[id];
        if n.state.phase == Phase::Chance && n.offset != n.end_offset {
            if branches.len() == HISTORIES || n.state.board.len() != 3 || n.children.len() > TURNS {
                return false;
            }
            let divisor = (48 - n.state.board.len()) as f64;
            branches.push(Branch {
                id,
                end,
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
        let active = if actor == self.p { own } else { opponent };
        let actions = n.children.len();
        let length = actions * active.len();
        let policy = &mut frame.policy[..length];
        let regrets = &mut stage.regrets[..length];
        compact::unpack_regret(
            &tables.regrets[n.offset..n.offset + length],
            tables.scales[id][0],
            regrets,
        );
        RiverSolve::normalize(regrets, policy, actions);
        let mut reaches = ActionReaches::new(
            active,
            policy,
            actions,
            [&mut frame.own, &mut frame.other, &mut frame.masses],
        );
        for (i, &child) in n.children.iter().enumerate() {
            let reach = reaches.get(i);
            let (mine, other) = if actor == self.p {
                (reach, opponent)
            } else {
                (own, reach)
            };
            let next = n.children.get(i + 1).copied().unwrap_or(end);
            if !self.collect(child, next, mine, other, tables, stage, tail, branches) {
                return false;
            }
        }
        true
    }
}
