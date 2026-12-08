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
        let (frame, tail) = scratch.split_first_mut().expect("bounded tree depth");
        let next_own = &mut frame.own[..own.len()];
        let next_other = &mut frame.other[..opponent.len()];
        value.fill(0.0);
        // Regret uses opponent reach; averaging uses own reach. Neither alone
        // permits skipping a training subtree. Exact zeros in BOTH do: every
        // descendant contribution is zero, with no epsilon/range/action pruning.
        if own.iter().all(|w| *w == 0.0) && opponent.iter().all(|w| *w == 0.0) {
            return;
        }
        let n = &self.nodes[id];
        if n.state.phase == Phase::Chance {
            #[cfg(feature = "parallel")]
            if n.children.len() >= 8 && own.len() >= 8 {
                if let Some(workers) = parallel.as_deref_mut() {
                    let values = &mut frame.children[..n.children.len() * own.len()];
                    self.chance(id, p, own, opponent, values, workers, tail.len());
                    for child in values.chunks(own.len()) {
                        for h in 0..value.len() {
                            value[h] += child[h];
                        }
                    }
                    return;
                }
            }
            let child_value = &mut frame.children[..own.len()];
            for a in 0..n.children.len() {
                let child = self.nodes[id].children[a];
                let kernel = self.kernel(self.nodes[child].context);
                for (h, w) in own.iter().enumerate() {
                    next_own[h] = if kernel.valid[p][h] { *w } else { 0.0 };
                }
                // Exactly 45 turns / 44 rivers per compatible private deal.
                // Mask both holdings, but apply chance probability only once.
                for (h, w) in opponent.iter().enumerate() {
                    next_other[h] = if kernel.valid[1 - p][h] {
                        w / (48 - self.nodes[id].state.board.len()) as f64
                    } else {
                        0.0
                    };
                }
                self.train(
                    child,
                    p,
                    next_own,
                    next_other,
                    child_value,
                    tail,
                    parallel.as_deref_mut(),
                );
                for h in 0..value.len() {
                    value[h] += child_value[h];
                }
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
            let children = &mut frame.children[..actions * own.len()];
            for a in 0..actions {
                for (h, w) in own.iter().enumerate() {
                    next_own[h] = w * policy[h * actions + a];
                }
                let child = &mut children[a * own.len()..(a + 1) * own.len()];
                self.train(
                    self.nodes[id].children[a],
                    p,
                    next_own,
                    opponent,
                    child,
                    tail,
                    parallel.as_deref_mut(),
                );
                for h in 0..own.len() {
                    let sigma = policy[h * actions + a];
                    value[h] += sigma * child[h];
                    self.average[offset + h * actions + a] += own[h] * sigma;
                }
            }
            for (a, child) in children.chunks(own.len()).enumerate() {
                for h in 0..own.len() {
                    self.regrets[offset + h * actions + a] += child[h] - value[h];
                }
            }
        } else {
            let child = &mut frame.children[..own.len()];
            for a in 0..actions {
                for (h, w) in opponent.iter().enumerate() {
                    next_other[h] = w * policy[h * actions + a];
                }
                self.train(
                    self.nodes[id].children[a],
                    p,
                    own,
                    next_other,
                    child,
                    tail,
                    parallel.as_deref_mut(),
                );
                for h in 0..own.len() {
                    value[h] += child[h];
                }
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
        let chance = (48 - self.nodes[id].state.board.len()) as f64;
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
                    };
                    let depth = worker.frames.len() - tail_depth;
                    for (&child, value) in children.iter().zip(values.chunks_mut(own.len())) {
                        let kernel = &hands[context_kernel[nodes[child].context]];
                        for (h, w) in own.iter().enumerate() {
                            worker.own[h] = if kernel.valid[p][h] { *w } else { 0.0 };
                        }
                        for (h, w) in opponent.iter().enumerate() {
                            worker.other[h] = if kernel.valid[1 - p][h] {
                                w / chance
                            } else {
                                0.0
                            };
                        }
                        work.train(
                            child,
                            p,
                            &worker.own[..own.len()],
                            &worker.other[..opponent.len()],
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
