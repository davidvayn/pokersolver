//! One ordered queue across the flop histories. Turn jobs own disjoint policy
//! subtrees. Eligible all-in jobs own disjoint result rows and do not write
//! policy. The optional selective schedule reuses turn continuation values
//! between refreshes. Public-card reductions retain their original order.

mod block;

use super::{
    compact, layout, mask_reach, scratch, ActionReaches, Phase, RiverSolve, Staging, Tables, Walk,
};

#[cfg(feature = "parallel")]
use crate::river::runout::FlopRows;

const TURNS: usize = 49;
const HISTORIES: usize = 3;
const CAP: usize = TURNS * HISTORIES;
const HANDS: usize = crate::river::kernel::MAX_FULL_BATCH_HANDS;
const RUNOUTS: usize = 3;
#[cfg(feature = "parallel")]
const RUNOUT_CHUNKS: usize = 4;
// Check-through, four bet/call lines, and four bet/raise/call lines.
const FULL_HISTORIES: usize = 9;
const FULL_RUNOUTS: usize = 11;

pub(super) struct Order {
    #[cfg(feature = "parallel")]
    gains: Vec<f64>,
    #[cfg(feature = "parallel")]
    first: usize,
    block: [block::Seat; 2],
}

impl Default for Order {
    fn default() -> Self {
        Self {
            #[cfg(feature = "parallel")]
            gains: vec![0.0; CAP],
            #[cfg(feature = "parallel")]
            first: 0,
            block: Default::default(),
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
    #[cfg(feature = "parallel")]
    gain: Option<&'a mut f64>,
    block: Option<block::Update<'a>>,
}

#[cfg(feature = "parallel")]
struct RunoutJob<'a> {
    rows: FlopRows<'a>,
    opponent: &'a [f64],
    first: usize,
    value: &'a mut [f64],
}

#[cfg(feature = "parallel")]
enum Work<'job, 'data> {
    Turn(&'job mut Job<'data>),
    Runout(&'job mut RunoutJob<'data>),
}

const fn dispatch_bytes(histories: usize, runouts: usize) -> usize {
    #[cfg(feature = "parallel")]
    let runout_jobs = runouts * RUNOUT_CHUNKS * size_of::<RunoutJob>();
    #[cfg(not(feature = "parallel"))]
    let runout_jobs = 0;
    histories * (size_of::<Branch>() + (2 + TURNS) * HANDS * 8)
        + histories * TURNS * size_of::<Job>()
        + CAP * size_of::<f64>()
        + runouts * (size_of::<Branch>() + 2 * HANDS * 8)
        + runout_jobs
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
        _lanes: &mut [Staging],
    ) -> Option<Vec<Branch>> {
        if (workers.is_empty() && self.block_iteration.is_none())
            || own.len().max(opponent.len()) > HANDS
        {
            return None;
        }
        let (histories, runouts) = if self.turn_cycle {
            (FULL_HISTORIES, FULL_RUNOUTS)
        } else {
            (HISTORIES, RUNOUTS)
        };
        let runouts = if workers.is_empty() { 0 } else { runouts };
        let limits = (histories, runouts);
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
        #[cfg(feature = "parallel")]
        let mut runout_jobs = Vec::with_capacity(runouts * RUNOUT_CHUNKS);
        #[cfg(feature = "parallel")]
        let mut gains = order.gains.iter_mut();
        #[cfg(feature = "parallel")]
        let sample = (!self.turn_cycle).then_some(order.first);
        let epoch = self.block_iteration.map(block::Epoch);
        let mut block_jobs = epoch.map(|_| {
            let count = branches
                .iter()
                .filter(|b| b.own.is_some())
                .map(|b| self.nodes[b.id].children.len())
                .sum();
            order.block[self.p].jobs(count, own.len()).enumerate()
        });
        let mut position = 0;
        let mut first = 0;
        let mut regrets = &mut *tables.regrets;
        let mut average = &mut *tables.average;
        let mut scales = &mut *tables.scales;
        for branch in &mut branches {
            let node = &self.nodes[branch.id];
            let Some(own_reach) = branch.own.as_deref() else {
                #[cfg(feature = "parallel")]
                {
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
                }
                continue;
            };
            let ids = &node.children;
            // A player's counterfactual regret depends on the other
            // seat's reach, including when this player could deviate here.
            // Undo the turn chance divisor only for scheduling the updates.
            let rare = epoch.is_some() && branch.opponent.iter().sum::<f64>() * 45.0 <= 0.01;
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
                    #[cfg(feature = "parallel")]
                    gain: sample.map(|_| gains.next().expect("bounded job count")),
                    block: block_jobs.as_mut().map(|jobs| {
                        let (index, (history, cache)) = jobs.next().expect("bounded block jobs");
                        block::Update::new(epoch.unwrap(), history, cache, index, rare)
                    }),
                    tables: Tables {
                        regrets: r,
                        average: a,
                        scales: s,
                        base: n.offset,
                        first: child,
                        #[cfg(feature = "parallel")]
                        sample,
                        #[cfg(feature = "parallel")]
                        gain: 0.0,
                    },
                });
            }
        }
        if self.turn_cycle {
            // Neighboring jobs for the same turn use the same river kernels.
            jobs.sort_unstable_by_key(|job| (self.nodes[job.child].context, job.child));
        }
        #[cfg(feature = "parallel")]
        if !self.turn_cycle {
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
        if workers.is_empty() {
            let (root, descendants) = scratch.split_first_mut().unwrap();
            for job in &mut jobs {
                let depth = self.nodes[job.child].depth;
                self.execute_turn(
                    job,
                    epoch,
                    stage,
                    &mut descendants[depth - 1..],
                    &mut root.own,
                    &mut root.other,
                );
            }
        }
        #[cfg(feature = "parallel")]
        if !workers.is_empty() {
            let count = workers.len();
            // Start a wave of turn jobs before overlapping root payoffs.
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
                for (i, (worker, stage)) in workers.iter_mut().zip(_lanes).enumerate() {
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
                        let depth = self.nodes[job.child].depth;
                        self.execute_turn(
                            job,
                            epoch,
                            stage,
                            &mut worker.frames[depth..],
                            &mut worker.own,
                            &mut worker.other,
                        );
                    };
                    if i + 1 == count {
                        run()
                    } else {
                        scope.spawn(move |_| run());
                    }
                }
            });
        }
        #[cfg(feature = "parallel")]
        drop(runout_jobs);
        drop(jobs);
        Some(branches)
    }

    fn execute_turn(
        &self,
        job: &mut Job,
        epoch: Option<block::Epoch>,
        stage: &mut Staging,
        frames: &mut [scratch::Frame],
        mine: &mut [f64],
        other: &mut [f64],
    ) {
        let n = &self.nodes[job.child];
        let kernel = self.kernel(n);
        let (walk, average_weight) = if let Some(update) = &mut job.block {
            if !update.refresh && update.replay(kernel, self.p, job.opponent, job.value) {
                return;
            }
            let (discount, weight) = update.discount(epoch.unwrap(), self.discount);
            (
                Walk {
                    discount,
                    selective_iteration: self.selective_iteration.filter(|&t| t <= block::WARMUP),
                    ..*self
                },
                weight,
            )
        } else {
            (Walk { ..*self }, 1.0)
        };
        let mine = &mut mine[..job.own.len()];
        let other = &mut other[..job.opponent.len()];
        mask_reach(job.own, &kernel.valid[self.p], mine);
        mask_reach(job.opponent, &kernel.valid[1 - self.p], other);
        if average_weight != 1.0 {
            for reach in mine.iter_mut() {
                *reach *= average_weight;
            }
        }
        walk.visit(
            job.child,
            job.end,
            mine,
            other,
            job.value,
            &mut job.tables,
            stage,
            frames,
            &mut [],
            &mut [],
        );
        if let Some(update) = &mut job.block {
            if update.save {
                let masses = &mut frames[0].masses[..mine.len()];
                kernel.masses_into(self.p, other, masses);
                update.record(job.value, masses);
            }
        }
        #[cfg(feature = "parallel")]
        if let Some(gain) = &mut job.gain {
            // Smooth the alternating seats' scheduling estimates.
            **gain = 0.75 * **gain + 0.25 * job.tables.gain;
        }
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
                return true;
            }
            #[cfg(feature = "parallel")]
            if self.adaptive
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
