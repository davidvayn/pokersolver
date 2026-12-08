//! Exact information-set evaluation: split only public chance branches, then
//! reduce in their original order. Each worker owns its bounded scratch pool.
use super::{scratch::ParallelFrame, RiverSolve};

impl RiverSolve {
    pub(super) fn evaluate_chance(
        &self,
        id: usize,
        p: usize,
        opponent: &[f64],
        values: &mut [f64],
        responses: Option<&mut [f64]>,
        workers: &mut [ParallelFrame],
        tail_depth: usize,
    ) {
        let children = &self.nodes[id].children;
        let width = self.game.spec.ranges[p].len();
        let lanes = workers.len();
        let chance = (48 - self.nodes[id].state.board.len()) as f64;
        // A scratch response slice is available even for profile-only calls;
        // the flag controls whether it is read or recursively populated.
        let certifying = responses.is_some();
        let mut unused = Vec::new();
        let responses = match responses {
            Some(v) => v,
            None => {
                unused.resize(values.len(), 0.0);
                &mut unused
            }
        };
        rayon::in_place_scope(|scope| {
            let mut start = 0;
            let mut output = values;
            let mut response_output = responses;
            for (lane, worker) in workers.iter_mut().enumerate() {
                let stop = (lane + 1) * children.len() / lanes;
                let children = &children[start..stop];
                start = stop;
                let (values, rest) = output.split_at_mut(children.len() * width);
                output = rest;
                let (responses, rest) = response_output.split_at_mut(children.len() * width);
                response_output = rest;
                let mut run = move || {
                    let depth = worker.evaluation.len() - tail_depth;
                    for ((&child, value), response) in children
                        .iter()
                        .zip(values.chunks_mut(width))
                        .zip(responses.chunks_mut(width))
                    {
                        let kernel = self.kernel(self.nodes[child].context);
                        for (h, w) in opponent.iter().enumerate() {
                            worker.other[h] = if kernel.valid[1 - p][h] {
                                w / chance
                            } else {
                                0.0
                            };
                        }
                        self.evaluate_into(
                            child,
                            p,
                            &worker.other[..opponent.len()],
                            if certifying { Some(response) } else { None },
                            value,
                            &mut worker.evaluation[depth..],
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
        });
    }
}
