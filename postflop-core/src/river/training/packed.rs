//! Bounded working set for wide flops. Nodes and cells are in the same
//! preorder as dense training. Each chance job owns a disjoint interval of
//! both tables and the corresponding node scales.
mod direct;
mod priority;
pub(in crate::river) mod seed_average;
use crate::river::TrainingSchedule;

use super::{
    accumulate, mask_reach, scratch, update_rows, ActionReaches, Discount, Hands, Node, Phase,
    RiverSolve, Runouts, Training, ValidatedGame,
};
use crate::{
    invalid,
    river::{compact, initialize, kernel, layout},
    CoreError,
};

pub(in crate::river) struct PackedTables {
    regrets: Vec<i16>,
    pub(in crate::river) average: Vec<u16>,
    pub(in crate::river) scales: Vec<[f64; 2]>,
    staging: Vec<Staging>,
    block: bool,
    turn_cycle: bool,
    accelerated: bool,
    adaptive: bool,
    priority: Option<priority::Order>,
}

struct Staging {
    regrets: Vec<f64>,
    average: Vec<f64>,
}

#[cfg(test)]
#[test]
fn finish_training_releases_staging_and_regrets_but_retains_the_average() {
    let mut tables = PackedTables {
        regrets: vec![-2, 3],
        average: vec![11, 12],
        scales: vec![[3.0, 4.0]],
        staging: vec![Staging {
            regrets: vec![0.0; 4],
            average: vec![0.0; 4],
        }],
        block: false,
        turn_cycle: false,
        accelerated: true,
        adaptive: true,
        priority: Some(priority::Order::default()),
    };
    tables.finish_training();

    assert_eq!(tables.regrets.capacity(), 0);
    assert_eq!(tables.staging.capacity(), 0);
    assert!(tables.priority.is_none());
    assert_eq!(tables.average, [11, 12]);
    assert_eq!(tables.scales, [[3.0, 4.0]]);
}

fn zeros<T: Copy + Default>(length: usize) -> Result<Vec<T>, CoreError> {
    let mut v = Vec::new();
    v.try_reserve_exact(length)
        .map_err(|_| invalid("allocation", "unable to allocate compact training storage"))?;
    v.resize(length, T::default());
    Ok(v)
}

impl PackedTables {
    pub(in crate::river) fn new(
        game: &ValidatedGame,
        nodes: &[Node],
        boards: &[Vec<u8>],
        hands: &[Hands],
        context_kernel: &[usize],
        cells: usize,
        workers: usize,
        schedule: TrainingSchedule,
        scratch: &mut [scratch::Frame],
        parallel: &mut [scratch::ParallelFrame],
    ) -> Result<Self, CoreError> {
        let conditioned = schedule == TrainingSchedule::WideFlopConditioned;
        let learned = conditioned || schedule == TrainingSchedule::WideFlopLearned;
        let block = schedule == TrainingSchedule::WideFlopActive
            || (learned
                && game.spec.betting.include_all_in
                && game.spec.stacks[0] > game.spec.pot_before_street / 2);
        // Use the complete context-ordered queue, including on deep games.
        let turn_cycle = learned
            || matches!(
                schedule,
                TrainingSchedule::WideFlopCycle | TrainingSchedule::WideFlopActive
            );
        let mut regrets = zeros(cells)?;
        let mut scales = zeros(nodes.len())?;
        if !conditioned {
            initialize::seed_compact(
                game,
                nodes,
                boards,
                hands,
                context_kernel,
                &mut regrets,
                &mut scales,
                learned,
            );
        }
        if !learned && schedule.adaptive_openings() {
            // Strengthen the opening prior without changing the seeded policy,
            // its support, or any average mass. Calls keep their original
            // scale because the pot already includes the outstanding wager.
            for (node, scale) in nodes.iter().zip(&mut scales) {
                if node.state.street_bets[0] == node.state.street_bets[1] {
                    scale[0] *= 2.0;
                }
                // A bet/raise/call can make the pot several times larger
                // while the counterfactual reach falls. For deep games
                // keep the opening prior anchored to the original pot.
                // The common factor leaves every initial policy unchanged.
                if matches!(
                    schedule,
                    TrainingSchedule::WideFlopCycle | TrainingSchedule::WideFlopActive
                ) && node.state.board.len() > 3
                    && game.spec.pot_before_street > 0
                    && game.spec.stacks.iter().min().copied().unwrap()
                        >= 10 * game.spec.pot_before_street
                {
                    scale[0] *=
                        game.spec.pot_before_street as f64 / node.state.pot_before_street as f64;
                }
            }
        }
        let size = game.spec.ranges.iter().map(Vec::len).max().unwrap()
            * layout::COMPACT_STAGING_CELLS_PER_HAND;
        let mut average = zeros(cells)?;
        if conditioned {
            initialize::conditional_seed::seed(
                game,
                nodes,
                boards,
                hands,
                context_kernel,
                &mut regrets,
                &mut average,
                &mut scales,
                scratch,
                parallel,
            )?;
        } else if learned {
            // A single prior contribution. DCFR discounts it with the same
            // factors as the rest of the average, starting at update one.
            const PRIOR_WEIGHT: f64 = 64.0;
            seed_average::seed(
                game,
                nodes,
                hands,
                context_kernel,
                &regrets,
                &mut average,
                &mut scales,
                PRIOR_WEIGHT,
                scratch,
                parallel,
            )?;
        }
        Ok(Self {
            adaptive: schedule.adaptive_openings(),
            block,
            turn_cycle,
            accelerated: schedule != TrainingSchedule::WideFlopCompact,
            priority: (block || (schedule.prioritizes_rivers() && workers > 0))
                .then(priority::Order::default),
            regrets,
            scales,
            average,
            staging: (0..=workers)
                .map(|_| {
                    Ok(Staging {
                        regrets: zeros(size)?,
                        average: zeros(size)?,
                    })
                })
                .collect::<Result<_, CoreError>>()?,
        })
    }

    pub(in crate::river) fn finish_training(&mut self) {
        self.regrets = Vec::new();
        self.staging = Vec::new();
        self.priority = None;
    }

    pub(in crate::river) fn train(
        &mut self,
        game: &ValidatedGame,
        nodes: &[Node],
        hands: &[Hands],
        context_kernel: &[usize],
        runouts: Option<&Runouts>,
        p: usize,
        own: &[f64],
        opponent: &[f64],
        value: &mut [f64],
        scratch: &mut [scratch::Frame],
        parallel: &mut [scratch::ParallelFrame],
        discount: Discount,
        selective_iteration: Option<u32>,
    ) {
        let walk = Walk {
            block_iteration: if self.block {
                selective_iteration
            } else {
                None
            },
            selective_iteration,
            turn_cycle: self.turn_cycle,
            accelerated: self.accelerated,
            adaptive: self.adaptive,
            game,
            nodes,
            hands,
            context_kernel,
            runouts,
            p,
            discount,
            finished: &[],
        };
        let mut tables = Tables {
            regrets: &mut self.regrets,
            average: &mut self.average,
            scales: &mut self.scales,
            base: 0,
            first: 0,
            #[cfg(feature = "parallel")]
            sample: None,
            #[cfg(feature = "parallel")]
            gain: 0.0,
        };
        let (stage, lanes) = self.staging.split_first_mut().unwrap();
        let branches = self.priority.as_mut().and_then(|order| {
            walk.dispatch(
                order,
                own,
                opponent,
                &mut tables,
                stage,
                scratch,
                parallel,
                lanes,
            )
        });
        let walk = Walk {
            finished: branches.as_deref().unwrap_or_default(),
            ..walk
        };
        walk.visit(
            0,
            nodes.len(),
            own,
            opponent,
            value,
            &mut tables,
            stage,
            scratch,
            parallel,
            lanes,
        );
    }
}

struct Tables<'a> {
    regrets: &'a mut [i16],
    average: &'a mut [u16],
    scales: &'a mut [[f64; 2]],
    base: usize,
    first: usize,
    #[cfg(feature = "parallel")]
    sample: Option<usize>,
    #[cfg(feature = "parallel")]
    gain: f64,
}

struct Walk<'a> {
    block_iteration: Option<u32>,
    selective_iteration: Option<u32>,
    turn_cycle: bool,
    accelerated: bool,
    adaptive: bool,
    game: &'a ValidatedGame,
    nodes: &'a [Node],
    hands: &'a [Hands],
    context_kernel: &'a [usize],
    runouts: Option<&'a Runouts>,
    p: usize,
    discount: Discount,
    finished: &'a [priority::Branch],
}

impl Walk<'_> {
    fn kernel(&self, n: &Node) -> &Hands {
        &self.hands[self.context_kernel[n.context]]
    }

    // Stage one whole river when it fits. This keeps the existing five-outcome
    // showdown kernel and the same per-history updates. Wider action menus
    // instead use the single-decision path, without enlarging the buffers.
    fn river(
        &self,
        id: usize,
        end: usize,
        own: &[f64],
        opponent: &[f64],
        value: &mut [f64],
        t: &mut Tables,
        stage: &mut Staging,
        scratch: &mut [scratch::Frame],
    ) {
        let root = &self.nodes[id];
        let length = root.end_offset - root.offset;
        let r = &mut stage.regrets[..length];
        let a = &mut stage.average[..length];
        let nodes = &self.nodes[id..end];
        let scales = &mut t.scales[id - t.first..end - t.first];
        for (n, scale) in nodes.iter().zip(scales.iter()) {
            let Some(actor) = n.state.to_act.map(usize::from) else {
                continue;
            };
            let len = n.actions.len() * self.game.spec.ranges[actor].len();
            let row = n.offset - t.base..n.offset - t.base + len;
            let local = n.offset - root.offset..n.offset - root.offset + len;
            compact::unpack_regret(&t.regrets[row.clone()], scale[0], &mut r[local.clone()]);
            // A player's average is touched only on that player's walk.
            if actor == self.p {
                compact::unpack_average(&t.average[row], scale[1], &mut a[local]);
            }
        }
        Training {
            game: self.game,
            nodes: self.nodes,
            hands: self.hands,
            context_kernel: self.context_kernel,
            runouts: None,
            batch_hand_limit: kernel::MAX_FULL_BATCH_HANDS,
            regrets: r,
            average: a,
            base: root.offset,
            discount: None,
            owner_only: Some(self.discount),
        }
        .train_walk(id, self.p, own, opponent, value, scratch, None, None);
        for (n, scale) in nodes.iter().zip(scales) {
            let Some(actor) = n.state.to_act.map(usize::from) else {
                continue;
            };
            if actor != self.p {
                continue;
            }
            let len = n.actions.len() * self.game.spec.ranges[actor].len();
            let row = n.offset - t.base..n.offset - t.base + len;
            let local = n.offset - root.offset..n.offset - root.offset + len;
            scale[0] = compact::pack_regret(&r[local.clone()], &mut t.regrets[row.clone()]);
            scale[1] = compact::pack_average(&a[local], &mut t.average[row]);
        }
    }

    fn visit(
        &self,
        id: usize,
        end: usize,
        own: &[f64],
        opponent: &[f64],
        value: &mut [f64],
        t: &mut Tables,
        stage: &mut Staging,
        scratch: &mut [scratch::Frame],
        parallel: &mut [scratch::ParallelFrame],
        lanes: &mut [Staging],
    ) {
        let n = &self.nodes[id];
        let p = self.p;
        if n.state.phase == Phase::Decision
            && n.state.board.len() == 5
            && n.end_offset - n.offset <= stage.regrets.len()
        {
            if self.accelerated && self.river_direct(id, own, opponent, value, t, stage, scratch) {
                return;
            }
            self.river(id, end, own, opponent, value, t, stage, scratch);
            return;
        }
        let (frame, tail) = scratch.split_first_mut().unwrap();
        if n.state.phase == Phase::Chance {
            if n.state.board.len() == 3 {
                if let Some(done) = self.finished.iter().find(|b| b.id == id) {
                    if n.offset == n.end_offset {
                        value.copy_from_slice(&done.values);
                    } else {
                        value.fill(0.0);
                        for child in done.values.chunks_exact(own.len()) {
                            accumulate(value, child);
                        }
                    }
                    return;
                }
            }
            if n.offset == n.end_offset
                && self.runouts.is_some_and(|runouts| {
                    if self.turn_cycle && n.state.board.len() == 4 {
                        runouts.values_cycle_at(id, p, opponent, value, self.kernel(n))
                    } else {
                        runouts.values_at(id, p, opponent, value, self.kernel(n))
                    }
                })
            {
                return;
            }
            let chance = (48 - n.state.board.len()) as f64;
            let weighted = &mut frame.masses[..opponent.len()];
            for (v, &reach) in weighted.iter_mut().zip(opponent) {
                *v = reach / chance
            }
            value.fill(0.0);
            #[cfg(feature = "parallel")]
            if !parallel.is_empty() && n.children.len() >= 8 && own.len() >= 8 {
                let values = &mut frame.children[..own.len() * n.children.len()];
                self.chance(id, end, own, weighted, values, t, parallel, lanes);
                for child in values.chunks_exact(own.len()) {
                    accumulate(value, child);
                }
                return;
            }
            let mine = &mut frame.own[..own.len()];
            let other = &mut frame.other[..opponent.len()];
            let child_value = &mut frame.children[..value.len()];
            for (i, &child) in n.children.iter().enumerate() {
                let k = self.kernel(&self.nodes[child]);
                mask_reach(own, &k.valid[p], mine);
                mask_reach(weighted, &k.valid[1 - p], other);
                let next = n.children.get(i + 1).copied().unwrap_or(end);
                self.visit(
                    child,
                    next,
                    mine,
                    other,
                    child_value,
                    t,
                    stage,
                    tail,
                    parallel,
                    lanes,
                );
                accumulate(value, child_value);
            }
            return;
        }
        if n.state.phase != Phase::Decision {
            self.kernel(n).values_into(
                p,
                opponent,
                n.payoffs[p],
                n.state.phase == Phase::Showdown,
                value,
                &mut frame.masses[..value.len()],
            );
            return;
        }
        let actor = n.state.to_act.unwrap() as usize;
        let actions = n.children.len();
        let reach = if actor == p { own } else { opponent };
        let length = actions * reach.len();
        let row = n.offset - t.base..n.offset - t.base + length;
        let policy = &mut frame.policy[..length];
        let scale = &mut t.scales[id - t.first];
        let regrets = &mut stage.regrets[..length];
        compact::unpack_regret(&t.regrets[row.clone()], scale[0], regrets);
        RiverSolve::normalize(regrets, policy, actions);
        let mut reaches = ActionReaches::new(
            reach,
            policy,
            actions,
            [&mut frame.own, &mut frame.other, &mut frame.masses],
        );
        if actor != p {
            value.fill(0.0);
            let child_value = &mut frame.children[..value.len()];
            for (i, &child) in n.children.iter().enumerate() {
                let next = n.children.get(i + 1).copied().unwrap_or(end);
                self.visit(
                    child,
                    next,
                    own,
                    reaches.get(i),
                    child_value,
                    t,
                    stage,
                    tail,
                    parallel,
                    lanes,
                );
                accumulate(value, child_value);
            }
            return;
        }
        let children = &mut frame.children[..actions * own.len()];
        for (i, (&child, child_value)) in n
            .children
            .iter()
            .zip(children.chunks_exact_mut(own.len()))
            .enumerate()
        {
            let next = n.children.get(i + 1).copied().unwrap_or(end);
            self.visit(
                child,
                next,
                reaches.get(i),
                opponent,
                child_value,
                t,
                stage,
                tail,
                parallel,
                lanes,
            );
        }
        // Descendants reused the staging buffer but cannot change this node.
        let scale = &mut t.scales[id - t.first];
        let regrets = &mut stage.regrets[..length];
        let average = &mut stage.average[..length];
        compact::unpack_regret(&t.regrets[row.clone()], scale[0], regrets);
        compact::unpack_average(&t.average[row.clone()], scale[1], average);
        let discount = Some(self.discount.at(n));
        update_rows(
            own,
            policy,
            children,
            regrets,
            average,
            value,
            actions,
            &n.regret_weights,
            discount,
        );
        // The opening row has just been updated. Back up its new expectation
        // to earlier decisions, reusing the child values already computed.
        // Average mass above still describes the strategy actually played.
        if self.block_iteration.is_some()
            && n.state.board.len() < 5
            && n.state.street_bets[0] == n.state.street_bets[1]
        {
            RiverSolve::normalize(regrets, policy, actions);
            for (i, v) in value.iter_mut().enumerate() {
                *v = (0..actions)
                    .map(|a| children[a * own.len() + i] * policy[i * actions + a])
                    .sum();
            }
        }
        scale[0] = compact::pack_regret(regrets, &mut t.regrets[row.clone()]);
        scale[1] = compact::pack_average(average, &mut t.average[row]);
    }

    // Claim whole public child subtrees. Each lane reuses its own staging
    // buffers, and the caller reduces the results in public card order.
    #[cfg(feature = "parallel")]
    fn chance(
        &self,
        id: usize,
        end: usize,
        own: &[f64],
        opponent: &[f64],
        values: &mut [f64],
        t: &mut Tables,
        workers: &mut [scratch::ParallelFrame],
        lanes: &mut [Staging],
    ) {
        let parent = &self.nodes[id];
        let children = &parent.children;
        let cells = parent.offset - t.base..parent.end_offset - t.base;
        let mut regrets = &mut t.regrets[cells.clone()];
        let mut average = &mut t.average[cells];
        let mut scales = &mut t.scales[children[0] - t.first..end - t.first];
        let queue = std::sync::Mutex::new(
            children
                .iter()
                .enumerate()
                .zip(values.chunks_exact_mut(own.len()))
                .map(move |((i, &child), out)| {
                    let n = &self.nodes[child];
                    let next = children.get(i + 1).copied().unwrap_or(end);
                    let cells = n.end_offset - n.offset;
                    let (r, rest) = std::mem::take(&mut regrets).split_at_mut(cells);
                    regrets = rest;
                    let (a, rest) = std::mem::take(&mut average).split_at_mut(cells);
                    average = rest;
                    let (s, rest) = std::mem::take(&mut scales).split_at_mut(next - child);
                    scales = rest;
                    (
                        child,
                        next,
                        Tables {
                            regrets: r,
                            average: a,
                            scales: s,
                            base: n.offset,
                            first: child,
                            sample: None,
                            gain: 0.0,
                        },
                        out,
                    )
                }),
        );
        let count = workers.len();
        rayon::in_place_scope(|scope| {
            for (i, (worker, stage)) in workers.iter_mut().zip(lanes).enumerate() {
                let queue = &queue;
                let mut run = move || loop {
                    let job = queue.lock().unwrap().next();
                    let Some((child, next, mut tables, out)) = job else {
                        break;
                    };
                    let n = &self.nodes[child];
                    let k = self.kernel(n);
                    let mine = &mut worker.own[..own.len()];
                    let other = &mut worker.other[..opponent.len()];
                    mask_reach(own, &k.valid[self.p], mine);
                    mask_reach(opponent, &k.valid[1 - self.p], other);
                    self.visit(
                        child,
                        next,
                        mine,
                        other,
                        out,
                        &mut tables,
                        stage,
                        &mut worker.frames[n.depth..],
                        &mut [],
                        &mut [],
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
}
