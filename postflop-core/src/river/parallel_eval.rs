//! Exact information-set evaluation: split only public chance branches, then
//! reduce in their original order. Each worker owns its bounded scratch pool.
use super::{mask_reach, scratch::ParallelFrame, RiverSolve};

impl RiverSolve {
    pub(super) fn evaluate_chance<const CERTIFYING: bool>(
        &self,
        id: usize,
        p: usize,
        weighted: &[f64],
        values: &mut [f64],
        responses: &mut [f64],
        workers: &mut [ParallelFrame],
        tail_depth: usize,
    ) {
        let children = &self.nodes[id].children;
        let width = self.game.spec.ranges[p].len();
        let lanes = workers.len();
        let response_width = if CERTIFYING { width } else { 0 };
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
                let (responses, rest) =
                    response_output.split_at_mut(children.len() * response_width);
                response_output = rest;
                let mut run = move || {
                    let mut responses = &mut *responses;
                    let depth = worker.evaluation.len() - tail_depth;
                    let reach = &mut worker.other[..weighted.len()];
                    for (&child, value) in children.iter().zip(values.chunks_exact_mut(width)) {
                        let (response, rest) = responses.split_at_mut(response_width);
                        responses = rest;
                        let kernel = self.kernel(self.nodes[child].context);
                        mask_reach(weighted, &kernel.valid[1 - p], reach);
                        self.evaluate_into::<CERTIFYING>(
                            child,
                            p,
                            reach,
                            response,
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
