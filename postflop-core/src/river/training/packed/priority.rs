//! One ordered queue across the flop histories. Turn jobs own disjoint policy
//! subtrees. Eligible all-in jobs own disjoint result rows and do not write
//! policy. The full walks and public-card reductions are unchanged.

use super::{
    compact, layout, mask_reach, scratch, ActionReaches, Phase, RiverSolve, Staging, Tables, Walk,
};

use crate::river::runout::FlopRows;

const TURNS: usize = 49;
const HISTORIES: usize = 3;
const CAP: usize = TURNS * HISTORIES;
const HANDS: usize = crate::river::kernel::MAX_FULL_BATCH_HANDS;
const RUNOUTS: usize = 3;
const RUNOUT_CHUNKS: usize = 4;
// Check-through, four bet/call lines, and four bet/raise/call lines.
const FULL_HISTORIES: usize = 9;
const FULL_RUNOUTS: usize = 11;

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
    own: Option<Vec<f64>>,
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
    gain: Option<&'a mut f64>,
}

struct RunoutJob<'a> {
    rows: FlopRows<'a>,
    opponent: &'a [f64],
    first: usize,
    value: &'a mut [f64],
}

enum Work<'job, 'data> {
    Turn(&'job mut Job<'data>),
    Runout(&'job mut RunoutJob<'data>),
}

const fn dispatch_bytes(histories: usize, runouts: usize) -> usize {
    histories * (size_of::<Branch>() + (2 + TURNS) * HANDS * 8)
        + histories * TURNS * size_of::<Job>()
        + CAP * size_of::<f64>()
        + runouts * (size_of::<Branch>() + 2 * HANDS * 8)
        + runouts * RUNOUT_CHUNKS * size_of::<RunoutJob>()
        + size_of::<Order>()
        + 4096
}

const _: () =
    assert!(dispatch_bytes(HISTORIES, RUNOUTS) <= layout::COMPACT_CHANCE_JOBS_BYTES as usize);
const _: () = assert!(
    dispatch_bytes(FULL_HISTORIES, FULL_RUNOUTS) <= layout::CYCLE_CHANCE_JOBS_BYTES as usize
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
        let limits = if self.turn_cycle {
            (FULL_HISTORIES, FULL_RUNOUTS)
        } else {
            (HISTORIES, RUNOUTS)
        };
        let (histories, runouts) = limits;
        // No policy writes before the fallback decision. Keep all histories
        // even when the player's current reach happens to be zero.
        let mut branches = Vec::with_capacity(histories + runouts);
        if !self.collect(
            0,
            self.nodes.len(),
            own,
            opponent,
            tables,
            stage,
            scratch,
            &mut branches,
            limits,
        ) || branches.iter().filter(|b| b.own.is_some()).count() < 2
        {
            return None;
        }
        let mut jobs = Vec::with_capacity(histories * TURNS);
        let mut runout_jobs = Vec::with_capacity(runouts * RUNOUT_CHUNKS);
        let mut gains = order.gains.iter_mut();
        let sample = (!self.turn_cycle).then_some(order.first);
        let mut position = 0;
        let mut first = 0;
        let mut regrets = &mut *tables.regrets;
        let mut average = &mut *tables.average;
        let mut scales = &mut *tables.scales;
        for branch in &mut branches {
            let node = &self.nodes[branch.id];
            let Some(own_reach) = branch.own.as_deref() else {
                let rows = self
                    .runouts
                    .and_then(|runouts| runouts.flop_rows(branch.id, self.p))
                    .expect("only cached row-addressable runouts were collected");
                self.kernel(node)
                    .masses_into(self.p, &branch.opponent, &mut branch.values);
                let chunk = own.len().div_ceil(RUNOUT_CHUNKS);
                for (i, value) in branch.values.chunks_mut(chunk).enumerate() {
                    runout_jobs.push(RunoutJob {
                        rows,
                        opponent: &branch.opponent,
                        first: i * chunk,
                        value,
                    });
                }
                continue;
            };
            let ids = &node.children;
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
                    own: own_reach,
                    opponent: &branch.opponent,
                    value,
                    gain: sample.map(|_| gains.next().expect("bounded job count")),
                    tables: Tables {
                        regrets: r,
                        average: a,
                        scales: s,
                        base: n.offset,
                        first: child,
                        sample,
                        gain: 0.0,
                    },
                });
            }
        }
        if self.turn_cycle {
            // Neighboring jobs for the same turn use the same river kernels.
            jobs.sort_unstable_by_key(|job| (self.nodes[job.child].state.board[3], job.child));
        } else {
            if self.p == 1 {
                order.first = (order.first + 1) % 16;
            }
            jobs.sort_unstable_by(|a, b| {
                b.gain
                    .as_deref()
                    .unwrap()
                    .total_cmp(a.gain.as_deref().unwrap())
                    .then(a.child.cmp(&b.child))
            });
        }
        let count = workers.len();
        // Start the original leading wave of turn jobs first. Root payoffs
        // can then overlap the remaining turn work, in the same worker scope.
        let leading_count = count.min(jobs.len());
        let (leading, remaining) = jobs.split_at_mut(leading_count);
        let queue = std::sync::Mutex::new(
            leading
                .iter_mut()
                .map(Work::Turn)
                .chain(runout_jobs.iter_mut().map(Work::Runout))
                .chain(remaining.iter_mut().map(Work::Turn)),
        );
        rayon::in_place_scope(|scope| {
            for (i, (worker, stage)) in workers.iter_mut().zip(lanes).enumerate() {
                let queue = &queue;
                let mut run = move || loop {
                    let job = queue.lock().unwrap().next();
                    let job = match job {
                        None => break,
                        Some(Work::Turn(job)) => job,
                        Some(Work::Runout(job)) => {
                            job.rows.price(job.opponent, job.first, job.value);
                            continue;
                        }
                    };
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
                    if let Some(gain) = &mut job.gain {
                        // Smooth the alternating seats' scheduling estimates.
                        **gain = 0.75 * **gain + 0.25 * job.tables.gain;
                    }
                };
                if i + 1 == count {
                    run()
                } else {
                    scope.spawn(move |_| run());
                }
            }
        });
        drop(queue);
        drop(runout_jobs);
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
        limits: (usize, usize),
    ) -> bool {
        let n = &self.nodes[id];
        if n.state.phase == Phase::Chance {
            if n.offset != n.end_offset {
                if n.state.board.len() != 3
                    || n.children.len() > TURNS
                    || branches.iter().filter(|b| b.own.is_some()).count() == limits.0
                {
                    return false;
                }
                let divisor = (48 - n.state.board.len()) as f64;
                branches.push(Branch {
                    id,
                    end,
                    own: Some(own.to_vec()),
                    opponent: opponent.iter().map(|w| w / divisor).collect(),
                    values: vec![0.0; n.children.len() * own.len()],
                });
            } else if self.adaptive
                && n.state.board.len() == 3
                && own.len() >= 256
                && branches.iter().filter(|b| b.own.is_none()).count() < limits.1
                && self
                    .runouts
                    .and_then(|runouts| runouts.flop_rows(id, self.p))
                    .is_some()
            {
                branches.push(Branch {
                    id,
                    end,
                    own: None,
                    opponent: opponent.to_vec(),
                    values: vec![0.0; own.len()],
                });
            }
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
            if !self.collect(
                child, next, mine, other, tables, stage, tail, branches, limits,
            ) {
                return false;
            }
        }
        true
    }
}
