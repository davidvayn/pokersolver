//! Disjoint subtree training borrows; immutable geometry/kernels are shared.
use super::{kernel::Hands, scratch, tree::Node, RiverSolve};
use crate::{game::ValidatedGame, rules::Phase};

pub(super) struct Training<'a> {
    pub game: &'a ValidatedGame,
    pub nodes: &'a [Node],
    pub hands: &'a [Hands],
    pub context_kernel: &'a [usize],
    pub regrets: &'a mut [f64],
    pub average: &'a mut [f64],
    pub base: usize,
    // Only the final traverser discounts policy rows, after reading the
    // undiscounted strategy and applying any updates from this iteration.
    pub discount: Option<(f64, f64)>,
}
impl Training<'_> {
    fn kernel(&self, context: usize) -> &Hands {
        &self.hands[self.context_kernel[context]]
    }
    pub(super) fn train(
        &mut self,
        id: usize,
        p: usize,
        own: &[f64],
        opponent: &[f64],
        value: &mut [f64],
        scratch: &mut [scratch::Frame],
        mut parallel: Option<&mut [scratch::ParallelFrame]>,
    ) {
        // Regret uses opponent reach; averaging uses own reach. Neither alone
        // permits skipping a training subtree. Exact zeros in BOTH do: every
        // descendant contribution is zero, with no epsilon/range/action pruning.
        let (frame, tail) = scratch.split_first_mut().expect("bounded tree depth");
        let n = &self.nodes[id];
        if own.iter().all(|w| *w == 0.0) && opponent.iter().all(|w| *w == 0.0) {
            value.fill(0.0);
            if let Some((positive, avg)) = self.discount {
                let start = n.offset - self.base;
                let end = n.end_offset - self.base;
                super::discount(
                    &mut self.regrets[start..end],
                    &mut self.average[start..end],
                    positive,
                    avg,
                );
            }
            return;
        }
        if n.state.phase == Phase::Chance {
            value.fill(0.0);
            let chance = (48 - n.state.board.len()) as f64;
            // Exactly 45 turns / 44 rivers per compatible private deal. Every
            // child uses the same divisions, with a different private-card mask.
            let weighted_other = &mut frame.masses[..opponent.len()];
            for (weighted, &reach) in weighted_other.iter_mut().zip(opponent) {
                *weighted = reach / chance;
            }
            #[cfg(feature = "parallel")]
            if n.children.len() >= 8 && own.len() >= 8 {
                if let Some(workers) = parallel.as_deref_mut() {
                    let values = &mut frame.children[..n.children.len() * own.len()];
                    self.chance(id, p, own, weighted_other, values, workers, tail.len());
                    for child in values.chunks_exact(own.len()) {
                        accumulate(value, child);
                    }
                    return;
                }
            }
            let next_own = &mut frame.own[..own.len()];
            let next_other = &mut frame.other[..opponent.len()];
            let child_value = &mut frame.children[..own.len()];
            for &child in &n.children {
                let kernel = self.kernel(self.nodes[child].context);
                mask_reach(own, &kernel.valid[p], next_own);
                mask_reach(weighted_other, &kernel.valid[1 - p], next_other);
                self.train(
                    child,
                    p,
                    next_own,
                    next_other,
                    child_value,
                    tail,
                    parallel.as_deref_mut(),
                );
                accumulate(value, child_value);
            }
            return;
        }
        if n.state.phase != Phase::Decision {
            self.kernel(n.context).values_into(
                p,
                opponent,
                n.payoffs[p],
                n.state.phase == Phase::Showdown,
                value,
                &mut frame.masses[..own.len()],
            );
            return;
        }
        let actor = n.state.to_act.unwrap() as usize;
        let actions = n.children.len();
        let offset = n.offset - self.base;
        // Each information set is visited once per traverser walk, and own
        // regret updates happen after all children. No normalized global copy is
        // needed; this is the same frozen-in-walk regret matching as before.
        let length = actions * self.game.spec.ranges[actor].len();
        let policy = &mut frame.policy[..length];
        RiverSolve::normalize(&self.regrets[offset..offset + length], policy, actions);
        if actor == p {
            let next_own = &mut frame.own[..own.len()];
            let values = &mut frame.children[..actions * own.len()];
            for (a, (&child, child_value)) in n
                .children
                .iter()
                .zip(values.chunks_exact_mut(own.len()))
                .enumerate()
            {
                action_reach(own, policy, actions, a, next_own);
                self.train(
                    child,
                    p,
                    next_own,
                    opponent,
                    child_value,
                    tail,
                    parallel.as_deref_mut(),
                );
            }
            // Children use disjoint rows. After walking them, finish each hand's
            // value and visit its contiguous regret and average cells together.
            let regrets = &mut self.regrets[offset..offset + length];
            let average = &mut self.average[offset..offset + length];
            let discount = self.discount;
            match actions {
                2 => update_rows::<2>(
                    own, policy, values, regrets, average, value, actions, discount,
                ),
                3 => update_rows::<3>(
                    own, policy, values, regrets, average, value, actions, discount,
                ),
                _ => update_rows::<0>(
                    own, policy, values, regrets, average, value, actions, discount,
                ),
            }
        } else {
            if let Some((positive, avg)) = self.discount {
                super::discount(
                    &mut self.regrets[offset..offset + length],
                    &mut self.average[offset..offset + length],
                    positive,
                    avg,
                );
            }
            value.fill(0.0);
            let next_other = &mut frame.other[..opponent.len()];
            let child_value = &mut frame.children[..own.len()];
            for (a, &child) in n.children.iter().enumerate() {
                action_reach(opponent, policy, actions, a, next_other);
                self.train(
                    child,
                    p,
                    own,
                    next_other,
                    child_value,
                    tail,
                    parallel.as_deref_mut(),
                );
                accumulate(value, child_value);
            }
        }
    }
    #[cfg(feature = "parallel")]
    fn chance(
        &mut self,
        id: usize,
        p: usize,
        own: &[f64],
        opponent: &[f64],
        values: &mut [f64],
        workers: &mut [scratch::ParallelFrame],
        tail_depth: usize,
    ) {
        let children = &self.nodes[id].children;
        let first = self.nodes[children[0]].offset;
        let end = self.nodes[*children.last().unwrap()].end_offset;
        let mut regrets = &mut self.regrets[first - self.base..end - self.base];
        let mut average = &mut self.average[first - self.base..end - self.base];
        let lanes = workers.len();
        let (game, nodes, hands, context_kernel) =
            (self.game, self.nodes, self.hands, self.context_kernel);
        let discount = self.discount;
        rayon::in_place_scope(|scope| {
            let mut expected = first;
            let mut start = 0;
            let mut output = values;
            for (lane, worker) in workers.iter_mut().enumerate() {
                let stop = (lane + 1) * children.len() / lanes;
                let children = &children[start..stop];
                let (values, rest) = output.split_at_mut(children.len() * own.len());
                output = rest;
                start = stop;
                let base = nodes[children[0]].offset;
                let end = nodes[*children.last().unwrap()].end_offset;
                assert_eq!(
                    base, expected,
                    "chance subtrees must tile disjoint policy storage"
                );
                expected = end;
                let (r, rest) = regrets.split_at_mut(end - base);
                regrets = rest;
                let (a, rest) = average.split_at_mut(end - base);
                average = rest;
                let mut run = move || {
                    let mut work = Training {
                        game,
                        nodes,
                        hands,
                        context_kernel,
                        regrets: r,
                        average: a,
                        base,
                        discount,
                    };
                    let depth = worker.frames.len() - tail_depth;
                    let own_scratch = &mut worker.own[..own.len()];
                    let other_scratch = &mut worker.other[..opponent.len()];
                    for (&child, value) in children.iter().zip(values.chunks_exact_mut(own.len())) {
                        let kernel = &hands[context_kernel[nodes[child].context]];
                        mask_reach(own, &kernel.valid[p], own_scratch);
                        mask_reach(opponent, &kernel.valid[1 - p], other_scratch);
                        work.train(
                            child,
                            p,
                            own_scratch,
                            other_scratch,
                            value,
                            &mut worker.frames[depth..],
                            None,
                        );
                    }
                };
                if lane + 1 == lanes {
                    run();
                } else {
                    scope.spawn(move |_| run());
                }
            }
            assert_eq!(expected, end);
        });
    }
}

fn mask_reach(reach: &[f64], valid: &[bool], out: &mut [f64]) {
    for (next, (&weight, &legal)) in out.iter_mut().zip(reach.iter().zip(valid)) {
        *next = if legal { weight } else { 0.0 };
    }
}

fn action_reach(reach: &[f64], policy: &[f64], actions: usize, action: usize, out: &mut [f64]) {
    for (next, (&weight, row)) in out
        .iter_mut()
        .zip(reach.iter().zip(policy.chunks_exact(actions)))
    {
        *next = weight * row[action];
    }
}

fn accumulate(value: &mut [f64], child: &[f64]) {
    for (value, &child) in value.iter_mut().zip(child) {
        *value += child;
    }
}

fn update_rows<const ACTIONS: usize>(
    own: &[f64],
    policy: &[f64],
    children: &[f64],
    regrets: &mut [f64],
    average: &mut [f64],
    value: &mut [f64],
    actions: usize,
    discount: Option<(f64, f64)>,
) {
    let actions = if ACTIONS == 0 { actions } else { ACTIONS };
    let width = own.len();
    for (h, (&reach, value)) in own.iter().zip(value).enumerate() {
        let start = h * actions;
        let policy = &policy[start..start + actions];
        let regrets = &mut regrets[start..start + actions];
        let average = &mut average[start..start + actions];
        let mut expected = 0.0;
        for (a, &sigma) in policy.iter().enumerate() {
            expected += sigma * children[a * width + h];
        }
        *value = expected;
        for (a, ((regret, average), &sigma)) in regrets
            .iter_mut()
            .zip(average.iter_mut())
            .zip(policy)
            .enumerate()
        {
            *regret += children[a * width + h] - expected;
            *average += reach * sigma;
        }
        if let Some((positive, avg)) = discount {
            super::discount(regrets, average, positive, avg);
        }
    }
}
