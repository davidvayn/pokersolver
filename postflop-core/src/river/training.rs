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
        // At a final fold/call, own reach no longer affects either leaf.
        // The two actions see exactly the same opposing reach when we act.
        let final_pair = actions == 2
            && self.nodes[n.children[0]].state.phase == Phase::Fold
            && self.nodes[n.children[1]].state.phase == Phase::Showdown;
        if actor == p {
            let values = &mut frame.children[..actions * own.len()];
            if final_pair {
                let (fold, call) = values.split_at_mut(own.len());
                let masses = &mut frame.masses[..own.len()];
                self.kernel(n.context).fold_call_into(
                    p,
                    opponent,
                    self.nodes[n.children[0]].payoffs[p][0],
                    self.nodes[n.children[1]].payoffs[p],
                    fold,
                    call,
                    masses,
                );
            } else {
                let mut reaches = ActionReaches::new(
                    own,
                    policy,
                    actions,
                    [&mut frame.own, &mut frame.other, &mut frame.masses],
                );
                for (a, (&child, child_value)) in n
                    .children
                    .iter()
                    .zip(values.chunks_exact_mut(own.len()))
                    .enumerate()
                {
                    self.train(
                        child,
                        p,
                        reaches.get(a),
                        opponent,
                        child_value,
                        tail,
                        parallel.as_deref_mut(),
                    );
                }
            }
            // Children use disjoint rows. After walking them, finish each hand's
            // value and visit its contiguous regret and average cells together.
            let regrets = &mut self.regrets[offset..offset + length];
            let average = &mut self.average[offset..offset + length];
            let discount = self.discount;
            match actions {
                2 => update_fixed_rows::<2, 4>(
                    own, policy, values, regrets, average, value, discount,
                ),
                3 => update_fixed_rows::<3, 6>(
                    own, policy, values, regrets, average, value, discount,
                ),
                _ => update_rows(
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
            let mut reaches = ActionReaches::new(
                opponent,
                policy,
                actions,
                [&mut frame.own, &mut frame.other, &mut frame.masses],
            );
            value.fill(0.0);
            let child_value = &mut frame.children[..own.len()];
            for (a, &child) in n.children.iter().enumerate() {
                if final_pair {
                    self.kernel(n.context).values_into(
                        p,
                        reaches.get(a),
                        self.nodes[child].payoffs[p],
                        a == 1,
                        child_value,
                        &mut tail[0].masses[..own.len()],
                    );
                } else {
                    self.train(
                        child,
                        p,
                        own,
                        reaches.get(a),
                        child_value,
                        tail,
                        parallel.as_deref_mut(),
                    );
                }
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
        // A turn branch contains a whole river tree. Fixed lane partitions
        // make every update wait for the slowest core. Hand out these large
        // branches on demand; cheaper river branches stay batched. The queue
        // owns only the unclaimed slices, never a lock during traversal.
        let batch = if nodes[id].state.board.len() == 3 {
            1
        } else {
            children.len().div_ceil(lanes)
        };
        let mut expected = first;
        let mut output = values;
        let jobs = std::sync::Mutex::new(children.chunks(batch).map(move |children| {
            let base = nodes[children[0]].offset;
            let end = nodes[*children.last().unwrap()].end_offset;
            assert_eq!(
                base, expected,
                "chance subtrees must tile disjoint policy storage"
            );
            expected = end;
            let (r, rest) = std::mem::take(&mut regrets).split_at_mut(end - base);
            regrets = rest;
            let (a, rest) = std::mem::take(&mut average).split_at_mut(end - base);
            average = rest;
            let (values, rest) =
                std::mem::take(&mut output).split_at_mut(children.len() * own.len());
            output = rest;
            (children, base, r, a, values)
        }));
        rayon::in_place_scope(|scope| {
            for (lane, worker) in workers.iter_mut().enumerate() {
                let jobs = &jobs;
                let mut run = move || loop {
                    let next = jobs.lock().unwrap().next();
                    let Some((children, base, r, a, values)) = next else {
                        break;
                    };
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
        });
    }
}

fn mask_reach(reach: &[f64], valid: &[bool], out: &mut [f64]) {
    for (next, (&weight, &legal)) in out.iter_mut().zip(reach.iter().zip(valid)) {
        *next = if legal { weight } else { 0.0 };
    }
}

// Every action uses the same parent reach. Read the common two- and
// three-action policy rows once and retain their child reaches in the three
// existing depth-local buffers. Wider grids still need only one buffer.
struct ActionReaches<'a> {
    reach: &'a [f64],
    policy: &'a [f64],
    actions: usize,
    next: [&'a mut [f64]; 3],
}

impl<'a> ActionReaches<'a> {
    fn new(
        reach: &'a [f64],
        policy: &'a [f64],
        actions: usize,
        [first, second, third]: [&'a mut [f64]; 3],
    ) -> Self {
        let width = reach.len();
        let first = &mut first[..width];
        let second = &mut second[..width];
        let third = &mut third[..width];
        match actions {
            2 => {
                for ((&reach, &[a, b]), (first, second)) in reach
                    .iter()
                    .zip(policy.as_chunks::<2>().0)
                    .zip(first.iter_mut().zip(second.iter_mut()))
                {
                    *first = reach * a;
                    *second = reach * b;
                }
            }
            3 => {
                for (((&reach, &[a, b, c]), (first, second)), third) in reach
                    .iter()
                    .zip(policy.as_chunks::<3>().0)
                    .zip(first.iter_mut().zip(second.iter_mut()))
                    .zip(third.iter_mut())
                {
                    *first = reach * a;
                    *second = reach * b;
                    *third = reach * c;
                }
            }
            _ => {}
        }
        Self {
            reach,
            policy,
            actions,
            next: [first, second, third],
        }
    }

    fn get(&mut self, action: usize) -> &[f64] {
        if matches!(self.actions, 2 | 3) {
            return self.next[action];
        }
        for (next, (&weight, row)) in self.next[0].iter_mut().zip(
            self.reach
                .iter()
                .zip(self.policy.chunks_exact(self.actions)),
        ) {
            *next = weight * row[action];
        }
        self.next[0]
    }
}

fn accumulate(value: &mut [f64], child: &[f64]) {
    for (value, &child) in value.iter_mut().zip(child) {
        *value += child;
    }
}

fn update_fixed_rows<const ACTIONS: usize, const PAIR: usize>(
    own: &[f64],
    policy: &[f64],
    children: &[f64],
    regrets: &mut [f64],
    average: &mut [f64],
    value: &mut [f64],
    discount: Option<(f64, f64)>,
) {
    let (first, rest) = children.split_at(own.len());
    let (second, third) = rest.split_at(own.len());
    let third = if ACTIONS == 3 { third } else { first };
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    let done = simd::update_pairs::<ACTIONS, PAIR>(
        own,
        policy,
        [first, second, third],
        regrets,
        average,
        value,
        discount,
    );
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    let done = 0;
    let row_offset = done * ACTIONS;
    for ((((&reach, policy), (regrets, average)), value), ((&a, &b), &c)) in own[done..]
        .iter()
        .zip(policy[row_offset..].as_chunks::<ACTIONS>().0)
        .zip(
            regrets[row_offset..]
                .as_chunks_mut::<ACTIONS>()
                .0
                .iter_mut()
                .zip(average[row_offset..].as_chunks_mut::<ACTIONS>().0),
        )
        .zip(&mut value[done..])
        .zip(
            first[done..]
                .iter()
                .zip(&second[done..])
                .zip(&third[done..]),
        )
    {
        let child = [a, b, c];
        let mut expected = 0.0;
        for a in 0..ACTIONS {
            expected += policy[a] * child[a];
        }
        *value = expected;
        for a in 0..ACTIONS {
            regrets[a] += child[a] - expected;
            average[a] += reach * policy[a];
        }
        if let Some((positive, avg)) = discount {
            super::discount(regrets, average, positive, avg);
        }
    }
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
pub(super) mod simd {
    use core::arch::wasm32::*;

    // The two actions in each row share their denominator. Keep x / total
    // on both lanes (no reciprocal) and the same uniform zero-row fallback.
    pub(in super::super) fn normalize_binary(source: &[f64], out: &mut [f64]) {
        let zero = f64x2_splat(0.0);
        let half = f64x2_splat(0.5);
        for (row, dst) in source
            .as_chunks::<2>()
            .0
            .iter()
            .zip(out.as_chunks_mut::<2>().0)
        {
            let r = load(row);
            let x = v128_bitselect(r, zero, f64x2_ge(r, zero));
            let total = f64x2_add(x, i64x2_shuffle::<1, 0>(x, x));
            let sigma = v128_bitselect(f64x2_div(x, total), half, f64x2_gt(total, zero));
            store(dst, sigma);
        }
    }

    #[inline]
    fn load(pair: &[f64; 2]) -> v128 {
        // SAFETY: The array contains 16 readable bytes. WASM supports unaligned loads.
        unsafe { v128_load(pair.as_ptr().cast()) }
    }

    #[inline]
    fn store(pair: &mut [f64; 2], value: v128) {
        // SAFETY: The array contains 16 writable bytes. WASM supports unaligned stores.
        unsafe { v128_store(pair.as_mut_ptr().cast(), value) }
    }

    // SIMD lanes are independent hands. Products, sums, and regret discounts
    // use the same operation order within each hand as the scalar update.
    #[inline]
    pub(super) fn update_pairs<const ACTIONS: usize, const PAIR: usize>(
        own: &[f64],
        policy: &[f64],
        [first, second, third]: [&[f64]; 3],
        regrets: &mut [f64],
        average: &mut [f64],
        value: &mut [f64],
        discount: Option<(f64, f64)>,
    ) -> usize {
        let zero = f64x2_splat(0.0);
        let factors = discount
            .map(|(positive, avg)| (f64x2_splat(positive), f64x2_splat(0.5), f64x2_splat(avg)));
        for ((((&reach, policy), (regrets, average)), value), ((a, b), c)) in own
            .as_chunks::<2>()
            .0
            .iter()
            .zip(policy.as_chunks::<PAIR>().0)
            .zip(
                regrets
                    .as_chunks_mut::<PAIR>()
                    .0
                    .iter_mut()
                    .zip(average.as_chunks_mut::<PAIR>().0),
            )
            .zip(value.as_chunks_mut::<2>().0)
            .zip(
                first
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .zip(second.as_chunks::<2>().0)
                    .zip(third.as_chunks::<2>().0),
            )
        {
            let policy = policy.as_chunks::<2>().0;
            let sigma0 = load(&policy[0]);
            let sigma1 = load(&policy[1]);
            let a = load(a);
            let b = load(b);
            let reach = load(&reach);

            // Repack hand-major policy into one vector of two hands per
            // action for the expected value, then repack child values into
            // hand-major layout for updating the regret cells.
            let (expected, sigma, children) = if ACTIONS == 3 {
                let sigma2 = load(&policy[2]);
                let c = load(c);
                let first = f64x2_mul(a, i64x2_shuffle::<0, 3>(sigma0, sigma1));
                let second = f64x2_mul(b, i64x2_shuffle::<1, 2>(sigma0, sigma2));
                let third = f64x2_mul(c, i64x2_shuffle::<0, 3>(sigma1, sigma2));
                (
                    f64x2_add(f64x2_add(f64x2_add(zero, first), second), third),
                    [sigma0, sigma1, sigma2],
                    [
                        i64x2_shuffle::<0, 2>(a, b),
                        i64x2_shuffle::<0, 3>(c, a),
                        i64x2_shuffle::<1, 3>(b, c),
                    ],
                )
            } else {
                let first = f64x2_mul(a, i64x2_shuffle::<0, 2>(sigma0, sigma1));
                let second = f64x2_mul(b, i64x2_shuffle::<1, 3>(sigma0, sigma1));
                (
                    f64x2_add(f64x2_add(zero, first), second),
                    [sigma0, sigma1, zero],
                    [
                        i64x2_shuffle::<0, 2>(a, b),
                        i64x2_shuffle::<1, 3>(a, b),
                        zero,
                    ],
                )
            };
            store(value, expected);
            let expected_per_cell = [
                i64x2_shuffle::<0, 0>(expected, expected),
                if ACTIONS == 3 {
                    expected
                } else {
                    i64x2_shuffle::<1, 1>(expected, expected)
                },
                i64x2_shuffle::<1, 1>(expected, expected),
            ];
            let reach_per_cell = [
                i64x2_shuffle::<0, 0>(reach, reach),
                if ACTIONS == 3 {
                    reach
                } else {
                    i64x2_shuffle::<1, 1>(reach, reach)
                },
                i64x2_shuffle::<1, 1>(reach, reach),
            ];
            let regrets = regrets.as_chunks_mut::<2>().0;
            let average = average.as_chunks_mut::<2>().0;
            for k in 0..ACTIONS {
                let mut r = f64x2_add(
                    load(&regrets[k]),
                    f64x2_sub(children[k], expected_per_cell[k]),
                );
                let mut avg = f64x2_add(load(&average[k]), f64x2_mul(reach_per_cell[k], sigma[k]));
                if let Some((positive, negative, factor)) = factors {
                    let scale = v128_bitselect(positive, negative, f64x2_ge(r, zero));
                    r = f64x2_mul(r, scale);
                    avg = f64x2_mul(avg, factor);
                }
                store(&mut regrets[k], r);
                store(&mut average[k], avg);
            }
        }
        own.len() & !1
    }
}

fn update_rows(
    own: &[f64],
    policy: &[f64],
    children: &[f64],
    regrets: &mut [f64],
    average: &mut [f64],
    value: &mut [f64],
    actions: usize,
    discount: Option<(f64, f64)>,
) {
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
