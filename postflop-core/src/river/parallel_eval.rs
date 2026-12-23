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
        // Flop checks assign entire turns to whichever lane is free.
        // Borrow disjoint destinations from an ordered iterator so reduction
        // stays in card order even when one lane finishes many more jobs.
        let mut pending = responses;
        let batch = if self.nodes[id].state.board.len() == 3 {
            1
        } else {
            children.len().div_ceil(lanes)
        };
        let work = std::sync::Mutex::new(
            children
                .chunks(batch)
                .zip(values.chunks_mut(batch * width))
                .map(|(cards, values)| {
                    let (output, rest) =
                        std::mem::take(&mut pending).split_at_mut(cards.len() * response_width);
                    pending = rest;
                    (cards, values, output)
                }),
        );
        rayon::in_place_scope(|scope| {
            for (lane, worker) in workers.iter_mut().enumerate() {
                let work = &work;
                let mut run = move || loop {
                    let next = work.lock().unwrap().next();
                    let Some((children, values, mut responses)) = next else {
                        break;
                    };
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
