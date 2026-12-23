//! Disjoint subtree training borrows; immutable geometry/kernels are shared.
use super::{kernel::Hands, runout::Runouts, scratch, tree::Node, Discount, RiverSolve};
use crate::{game::ValidatedGame, rules::Phase};

mod final_pair;
#[cfg(feature = "parallel")]
mod flop_frontier;
#[cfg(feature = "parallel")]
use flop_frontier::FlopBranch;
#[cfg(not(feature = "parallel"))]
struct FlopBranch;
mod river_batch;
mod river_block;
pub(super) use river_block::supports_river_block;

#[inline]
fn normalize_rows(
    regrets: &mut [f64],
    average: &mut [f64],
    policy: &mut [f64],
    actions: usize,
    discount: Option<Discount>,
) {
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    if let Some(factors) = discount {
        if simd::normalize_and_discount(regrets, average, policy, actions, factors) {
            return;
        }
    }
    RiverSolve::normalize(regrets, policy, actions);
    if let Some(factors) = discount {
        super::discount(regrets, average, factors);
    }
}

pub(super) struct Training<'a> {
    pub game: &'a ValidatedGame,
    pub nodes: &'a [Node],
    pub hands: &'a [Hands],
    pub context_kernel: &'a [usize],
    pub runouts: Option<&'a Runouts>,
    pub batch_hand_limit: usize,
    pub regrets: &'a mut [f64],
    pub average: &'a mut [f64],
    pub base: usize,
    // Both walks need the pre-discount regrets. Only the owner adds to
    // average mass, so the batched path can finish it on the owner's walk.
    pub discount: Option<Discount>,
    pub early_average: Option<f64>,
}
impl Discount {
    pub(super) fn changes_regret(self) -> bool {
        self.positive != 1.0 || self.negative != 1.0
    }

    // Keep more negative regret when facing a wager. The fold/call fast
    // path is always a response, so it uses the original factors directly.
    fn at(self, node: &Node) -> Self {
        if self.changes_regret() && node.state.street_bets[0] == node.state.street_bets[1] {
            Self {
                negative: 0.5,
                ..self
            }
        } else {
            self
        }
    }
}

impl Training<'_> {
    fn own_discount(&self) -> Option<Discount> {
        self.discount.or_else(|| {
            self.early_average.map(|average| Discount {
                positive: 1.0,
                negative: 1.0,
                average,
            })
        })
    }

    fn opponent_discount(&self) -> Option<Discount> {
        self.discount.map(|d| {
            if self.batch_hand_limit > 0 {
                Discount { average: 1.0, ..d }
            } else {
                d
            }
        })
    }

    fn discount_skipped(&mut self, id: usize, p: usize) {
        let own = self.own_discount();
        let other = self.opponent_discount();
        if own.is_none() && other.is_none() {
            return;
        }
        let n = &self.nodes[id];
        if let Some(factors) = self
            .discount
            .filter(|d| self.batch_hand_limit == 0 && d.negative == 0.5)
        {
            let range = n.offset - self.base..n.end_offset - self.base;
            super::discount(
                &mut self.regrets[range.clone()],
                &mut self.average[range],
                factors,
            );
            return;
        }
        // A skipped subtree receives the same seat-specific factors as a
        // visited decision, including an owner discount on the first walk.
        for node in &self.nodes[id..] {
            if node.offset >= n.end_offset {
                break;
            }
            let Some(actor) = node.state.to_act.map(usize::from) else {
                continue;
            };
            let factors = if actor == p { own } else { other };
            let Some(factors) = factors else {
                continue;
            };
            let start = node.offset - self.base;
            let end = start + node.actions.len() * self.game.spec.ranges[actor].len();
            super::discount(
                &mut self.regrets[start..end],
                &mut self.average[start..end],
                factors.at(node),
            );
        }
    }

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
        parallel: Option<&mut [scratch::ParallelFrame]>,
    ) {
        #[cfg(feature = "parallel")]
        let mut parallel = parallel;
        #[cfg(feature = "parallel")]
        if self.batch_hand_limit > 0 && id == 0 {
            if let Some(workers) = parallel.as_deref_mut() {
                if self.train_flop_frontier(p, own, opponent, value, scratch, workers) {
                    return;
                }
            }
        }
        self.train_walk(id, p, own, opponent, value, scratch, parallel, None);
    }

    fn train_walk(
        &mut self,
        id: usize,
        p: usize,
        own: &[f64],
        opponent: &[f64],
        value: &mut [f64],
        scratch: &mut [scratch::Frame],
        mut parallel: Option<&mut [scratch::ParallelFrame]>,
        frontier: Option<&[FlopBranch]>,
    ) {
        // Regret uses opponent reach; averaging uses own reach. Neither alone
        // permits skipping a training subtree. Exact zeros in BOTH do: every
        // descendant contribution is zero, with no epsilon/range/action pruning.
        let (frame, tail) = scratch.split_first_mut().expect("bounded tree depth");
        let n = &self.nodes[id];
        if own.iter().all(|w| *w == 0.0) && opponent.iter().all(|w| *w == 0.0) {
            value.fill(0.0);
            self.discount_skipped(id, p);
            return;
        }
        if n.river_block {
            self.river_block(id, p, own, opponent, value, frame, tail);
            return;
        }
        if n.state.phase == Phase::Chance {
            value.fill(0.0);
            #[cfg(feature = "parallel")]
            if n.state.board.len() == 3 && n.offset != n.end_offset {
                if let Some(branch) =
                    frontier.and_then(|branches| branches.iter().find(|b| b.id == id))
                {
                    for child in branch.values.chunks_exact(own.len()) {
                        accumulate(value, child);
                    }
                    return;
                }
            }
            let chance = (48 - n.state.board.len()) as f64;
            // A chance subtree without decision cells only deals out to
            // showdown. Terminal payoffs depend solely on opposing reach.
            let terminal = n.offset == n.end_offset;
            if terminal {
                if opponent.iter().all(|&reach| reach == 0.0) {
                    return;
                }
                if self
                    .runouts
                    .is_some_and(|runouts| runouts.values(id, p, opponent, value))
                {
                    return;
                }
            }
            let flop_runout = terminal && n.state.board.len() == 3;
            // Exactly 45 turns / 44 rivers per compatible private deal. Every
            // child uses the same divisions, with a different private-card mask.
            let weighted_other = &mut frame.masses[..opponent.len()];
            for (weighted, &reach) in weighted_other.iter_mut().zip(opponent) {
                *weighted = reach / chance;
            }
            if flop_runout {
                // The final board mask also removes every holding blocked on
                // the turn. Apply it after the two original divisions.
                for weighted in weighted_other.iter_mut() {
                    *weighted /= 44.0;
                }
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
            if terminal {
                if flop_runout {
                    let child_value = &mut frame.children[..own.len()];
                    for &turn in &n.children {
                        self.terminal_rivers(turn, p, weighted_other, child_value, &mut tail[0]);
                        accumulate(value, child_value);
                    }
                } else {
                    self.terminal_rivers(id, p, weighted_other, value, &mut tail[0]);
                }
                return;
            }
            let next_own = &mut frame.own[..own.len()];
            let next_other = &mut frame.other[..opponent.len()];
            let child_value = &mut frame.children[..own.len()];
            for &child in &n.children {
                let kernel = self.kernel(self.nodes[child].context);
                mask_reach(own, &kernel.valid[p], next_own);
                mask_reach(weighted_other, &kernel.valid[1 - p], next_other);
                self.train_walk(
                    child,
                    p,
                    next_own,
                    next_other,
                    child_value,
                    tail,
                    parallel.as_deref_mut(),
                    frontier,
                );
                accumulate(value, child_value);
            }
            return;
        }
        if n.state.phase != Phase::Decision {
            self.terminal_value(n, p, opponent, value, &mut frame.masses[..own.len()]);
            return;
        }
        let actor = n.state.to_act.unwrap() as usize;
        let actions = n.children.len();
        if actions == 2
            && self.nodes[n.children[0]].state.phase == Phase::Fold
            && self.nodes[n.children[1]].state.phase == Phase::Showdown
        {
            self.final_pair(id, p, own, opponent, value, frame);
            return;
        }
        let offset = n.offset - self.base;
        // Each information set is visited once per traverser walk, and own
        // regret updates happen after all children. No normalized global copy is
        // needed; this is the same frozen-in-walk regret matching as before.
        let length = actions * self.game.spec.ranges[actor].len();
        let policy = &mut frame.policy[..length];
        let discount = if actor != p {
            self.opponent_discount().map(|d| d.at(n))
        } else {
            None
        };
        normalize_rows(
            &mut self.regrets[offset..offset + length],
            &mut self.average[offset..offset + length],
            policy,
            actions,
            discount,
        );
        if actor == p {
            let values = &mut frame.children[..actions * own.len()];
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
                let child_node = &self.nodes[child];
                if matches!(child_node.state.phase, Phase::Fold | Phase::Showdown) {
                    self.terminal_value(
                        child_node,
                        p,
                        opponent,
                        child_value,
                        &mut tail[0].masses[..own.len()],
                    );
                } else {
                    self.train_walk(
                        child,
                        p,
                        reaches.get(a),
                        opponent,
                        child_value,
                        tail,
                        parallel.as_deref_mut(),
                        frontier,
                    );
                }
            }
            // Children use disjoint rows. After walking them, finish each hand's
            // value and visit its contiguous regret and average cells together.
            let discount = self.own_discount().map(|d| d.at(n));
            let regrets = &mut self.regrets[offset..offset + length];
            let average = &mut self.average[offset..offset + length];
            match actions {
                2 => update_fixed_rows::<2, 4, true>(
                    own,
                    policy,
                    values,
                    regrets,
                    average,
                    value,
                    &n.regret_weights,
                    discount,
                ),
                3 => update_fixed_rows::<3, 6, true>(
                    own,
                    policy,
                    values,
                    regrets,
                    average,
                    value,
                    &n.regret_weights,
                    discount,
                ),
                _ => update_rows(
                    own,
                    policy,
                    values,
                    regrets,
                    average,
                    value,
                    actions,
                    &n.regret_weights,
                    discount,
                ),
            }
        } else {
            let mut reaches = ActionReaches::new(
                opponent,
                policy,
                actions,
                [&mut frame.own, &mut frame.other, &mut frame.masses],
            );
            value.fill(0.0);
            let child_value = &mut frame.children[..own.len()];
            for (a, &child) in n.children.iter().enumerate() {
                let child_node = &self.nodes[child];
                if matches!(child_node.state.phase, Phase::Fold | Phase::Showdown) {
                    self.terminal_value(
                        child_node,
                        p,
                        reaches.get(a),
                        child_value,
                        &mut tail[0].masses[..own.len()],
                    );
                } else {
                    self.train_walk(
                        child,
                        p,
                        own,
                        reaches.get(a),
                        child_value,
                        tail,
                        parallel.as_deref_mut(),
                        frontier,
                    );
                }
                accumulate(value, child_value);
            }
        }
    }

    #[inline]
    fn terminal_value(
        &self,
        node: &Node,
        p: usize,
        opponent: &[f64],
        value: &mut [f64],
        masses: &mut [f64],
    ) {
        self.kernel(node.context).values_into(
            p,
            opponent,
            node.payoffs[p],
            node.state.phase == Phase::Showdown,
            value,
            masses,
        );
    }

    fn terminal_rivers(
        &self,
        id: usize,
        p: usize,
        weighted_other: &[f64],
        value: &mut [f64],
        frame: &mut scratch::Frame,
    ) {
        value.fill(0.0);
        let masked = &mut frame.other[..weighted_other.len()];
        let child_value = &mut frame.children[..value.len()];
        let masses = &mut frame.masses[..value.len()];
        for &id in &self.nodes[id].children {
            let child = &self.nodes[id];
            let kernel = self.kernel(child.context);
            mask_reach(weighted_other, &kernel.valid[1 - p], masked);
            kernel.values_into(p, masked, child.payoffs[p], true, child_value, masses);
            accumulate(value, child_value);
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
        let n = &self.nodes[id];
        let children = &n.children;
        let terminal = n.offset == n.end_offset;
        let dealing_turn = n.state.board.len() == 3;
        let first = self.nodes[children[0]].offset;
        let end = self.nodes[*children.last().unwrap()].end_offset;
        let mut regrets = &mut self.regrets[first - self.base..end - self.base];
        let mut average = &mut self.average[first - self.base..end - self.base];
        let lanes = workers.len();
        let (game, nodes, hands, context_kernel) =
            (self.game, self.nodes, self.hands, self.context_kernel);
        let discount = self.discount;
        let early_average = self.early_average;
        let runouts = self.runouts;
        let batch_hand_limit = self.batch_hand_limit;
        // A turn branch contains a whole river tree. Fixed lane partitions
        // make every update wait for the slowest core. Hand out these large
        // branches on demand; cheaper river branches stay batched. The queue
        // owns only the unclaimed slices, never a lock during traversal.
        let batch = if dealing_turn {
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
                        runouts,
                        batch_hand_limit,
                        regrets: r,
                        average: a,
                        base,
                        discount,
                        early_average,
                    };
                    let depth = worker.frames.len() - tail_depth;
                    let own_scratch = &mut worker.own[..own.len()];
                    let other_scratch = &mut worker.other[..opponent.len()];
                    for (&child, value) in children.iter().zip(values.chunks_exact_mut(own.len())) {
                        if terminal && dealing_turn {
                            work.terminal_rivers(
                                child,
                                p,
                                opponent,
                                value,
                                &mut worker.frames[depth],
                            );
                            continue;
                        }
                        let node = &nodes[child];
                        let kernel = &hands[context_kernel[node.context]];
                        mask_reach(opponent, &kernel.valid[1 - p], other_scratch);
                        if terminal {
                            work.terminal_value(
                                node,
                                p,
                                other_scratch,
                                value,
                                &mut worker.frames[depth].masses[..own.len()],
                            );
                            continue;
                        }
                        mask_reach(own, &kernel.valid[p], own_scratch);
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
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    let done = simd::mask_reach(reach, valid, out);
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    let done = 0;
    for (next, (&weight, &legal)) in out[done..]
        .iter_mut()
        .zip(reach[done..].iter().zip(&valid[done..]))
    {
        *next = if legal { weight } else { 0.0 };
    }
}

// An opponent decision needs action reaches, so keep its policy local to
// the row. If discounting, form the reaches from the original regrets.
#[inline]
fn fixed_opponent_reaches<const ACTIONS: usize>(
    reach: &[f64],
    regrets: &mut [f64],
    average: &mut [f64],
    [first, second, third]: [&mut [f64]; 3],
    discount: Option<Discount>,
) {
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    let done = if ACTIONS == 2 {
        simd::binary_reaches(reach, regrets, average, first, second, discount);
        reach.len()
    } else {
        simd::ternary_reaches(reach, regrets, average, first, second, third, discount)
    };
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    let done = 0;
    let offset = done * ACTIONS;
    for (i, (&w, (r, a))) in reach[done..]
        .iter()
        .zip(
            regrets[offset..]
                .as_chunks_mut::<ACTIONS>()
                .0
                .iter_mut()
                .zip(average[offset..].as_chunks_mut::<ACTIONS>().0),
        )
        .enumerate()
    {
        let mut policy = [0.0; ACTIONS];
        RiverSolve::normalize(r, &mut policy, ACTIONS);
        let i = done + i;
        first[i] = w * policy[0];
        second[i] = w * policy[1];
        if ACTIONS == 3 {
            third[i] = w * policy[2];
        }
        if let Some(factors) = discount {
            super::discount(r, a, factors);
        }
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

fn update_fixed_rows<const ACTIONS: usize, const PAIR: usize, const HAS_POLICY: bool>(
    own: &[f64],
    policy: &[f64],
    children: &[f64],
    regrets: &mut [f64],
    average: &mut [f64],
    value: &mut [f64],
    weights: &[f64],
    discount: Option<Discount>,
) {
    let (first, rest) = children.split_at(own.len());
    let (second, third) = rest.split_at(own.len());
    let third = if ACTIONS == 3 { third } else { first };
    update_fixed_action_values::<ACTIONS, PAIR, HAS_POLICY, false, false>(
        own,
        policy,
        [first, second, third],
        1.0,
        regrets,
        average,
        value,
        weights,
        discount,
    );
}

fn update_fixed_action_values<
    const ACTIONS: usize,
    const PAIR: usize,
    const HAS_POLICY: bool,
    const SCALE_FIRST: bool,
    const ACCUMULATE: bool,
>(
    own: &[f64],
    policy: &[f64],
    [first, second, third]: [&[f64]; 3],
    first_scale: f64,
    regrets: &mut [f64],
    average: &mut [f64],
    value: &mut [f64],
    weights: &[f64],
    discount: Option<Discount>,
) {
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    let done = simd::update_pairs::<ACTIONS, PAIR, HAS_POLICY, SCALE_FIRST, ACCUMULATE>(
        own,
        policy,
        [first, second, third],
        first_scale,
        regrets,
        average,
        value,
        weights,
        discount,
    );
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    let done = 0;
    let row_offset = done * ACTIONS;
    let rows = policy.as_chunks::<ACTIONS>().0;
    for (i, (((&reach, (regrets, average)), value), ((&a, &b), &c))) in own[done..]
        .iter()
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
        .enumerate()
    {
        let policy = if HAS_POLICY {
            rows[done + i]
        } else {
            let mut row = [0.0; ACTIONS];
            RiverSolve::normalize(regrets, &mut row, ACTIONS);
            row
        };
        let child = [if SCALE_FIRST { a * first_scale } else { a }, b, c];
        let mut expected = 0.0;
        for a in 0..ACTIONS {
            expected += policy[a] * child[a];
        }
        if ACCUMULATE {
            *value += expected;
        } else {
            *value = expected;
        }
        for a in 0..ACTIONS {
            regrets[a] += (child[a] - expected) * weights[a];
            average[a] += reach * policy[a];
        }
        if let Some(factors) = discount {
            super::discount(regrets, average, factors);
        }
    }
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
pub(super) mod simd {
    use super::Discount;
    use core::arch::wasm32::*;

    #[inline]
    fn mask_reach_pair<const A: usize, const B: usize>(reach: &[f64; 2], legal: v128) -> v128 {
        let mask = i8x16_shuffle::<A, A, A, A, A, A, A, A, B, B, B, B, B, B, B, B>(legal, legal);
        v128_and(load(reach), mask)
    }

    pub(super) fn mask_reach(reach: &[f64], valid: &[bool], out: &mut [f64]) -> usize {
        for ((reach, valid), out) in reach
            .as_chunks::<8>()
            .0
            .iter()
            .zip(valid.as_chunks::<8>().0)
            .zip(out.as_chunks_mut::<8>().0)
        {
            // SAFETY: Eight bools occupy eight readable bytes and WASM supports unaligned loads.
            let bytes = unsafe { v128_load64_zero(valid.as_ptr().cast()) };
            let legal = i8x16_ne(bytes, i8x16_splat(0));
            let [a, b, c, d] = reach.as_chunks::<2>().0 else {
                unreachable!();
            };
            let [first, second, third, fourth] = out.as_chunks_mut::<2>().0 else {
                unreachable!();
            };
            store(first, mask_reach_pair::<0, 1>(a, legal));
            store(second, mask_reach_pair::<2, 3>(b, legal));
            store(third, mask_reach_pair::<4, 5>(c, legal));
            store(fourth, mask_reach_pair::<6, 7>(d, legal));
        }
        reach.len().min(valid.len()).min(out.len()) & !7
    }

    #[inline]
    fn positive(x: v128, zero: v128) -> v128 {
        v128_bitselect(x, zero, f64x2_ge(x, zero))
    }

    // Read two hand-major rows as [a0 b0] [c0 a1] [b1 c1].
    // With one vector per action, all three actions share the total and mask.
    #[inline]
    fn ternary_action_policy([ab, ca, bc]: [v128; 3]) -> [v128; 3] {
        let zero = f64x2_splat(0.0);
        let third = f64x2_splat(1.0 / 3.0);
        let [ab, ca, bc] = [ab, ca, bc].map(|x| positive(x, zero));
        let a = i64x2_shuffle::<0, 3>(ab, ca);
        let b = i64x2_shuffle::<1, 2>(ab, bc);
        let c = i64x2_shuffle::<0, 3>(ca, bc);
        let total = f64x2_add(f64x2_add(a, b), c);
        let valid = f64x2_gt(total, zero);
        [a, b, c].map(|x| v128_bitselect(f64x2_div(x, total), third, valid))
    }

    #[inline]
    fn pack_ternary_policy([a, b, c]: [v128; 3]) -> [v128; 3] {
        [
            i64x2_shuffle::<0, 2>(a, b),
            i64x2_shuffle::<0, 3>(c, a),
            i64x2_shuffle::<1, 3>(b, c),
        ]
    }

    #[inline]
    fn ternary_policy(rows: [v128; 3]) -> [v128; 3] {
        pack_ternary_policy(ternary_action_policy(rows))
    }

    #[inline]
    fn load_ternary_pair(rows: &[f64; 6]) -> [v128; 3] {
        let cells = rows.as_chunks::<2>().0;
        [load(&cells[0]), load(&cells[1]), load(&cells[2])]
    }

    #[inline]
    fn store_ternary_pair(rows: &mut [f64; 6], [a, b, c]: [v128; 3]) {
        let cells = rows.as_chunks_mut::<2>().0;
        store(&mut cells[0], a);
        store(&mut cells[1], b);
        store(&mut cells[2], c);
    }

    fn normalize_ternary_tail(source: &[f64], out: &mut [f64]) {
        let sum = source.iter().map(|x| x.max(0.0)).sum::<f64>();
        for (v, &x) in out.iter_mut().zip(source) {
            *v = if sum > 0.0 {
                x.max(0.0) / sum
            } else {
                1.0 / 3.0
            };
        }
    }

    pub(in super::super) fn normalize_ternary(source: &[f64], out: &mut [f64]) {
        let (pairs, last) = source.as_chunks::<6>();
        let (dest, tail) = out.as_chunks_mut::<6>();
        for (r, dst) in pairs.iter().zip(dest) {
            store_ternary_pair(dst, ternary_policy(load_ternary_pair(r)));
        }
        if !last.is_empty() {
            normalize_ternary_tail(last, tail);
        }
    }

    // The two actions in each row share their denominator. Keep x / total
    // on both lanes (no reciprocal) and the same uniform zero-row fallback.
    #[inline]
    fn binary_policy(r: v128) -> v128 {
        let zero = f64x2_splat(0.0);
        let half = f64x2_splat(0.5);
        let x = positive(r, zero);
        let total = f64x2_add(x, i64x2_shuffle::<1, 0>(x, x));
        v128_bitselect(f64x2_div(x, total), half, f64x2_gt(total, zero))
    }

    #[inline]
    fn binary_action_policy(left: v128, right: v128) -> [v128; 2] {
        let zero = f64x2_splat(0.0);
        let half = f64x2_splat(0.5);
        let a = positive(i64x2_shuffle::<0, 2>(left, right), zero);
        let b = positive(i64x2_shuffle::<1, 3>(left, right), zero);
        let total = f64x2_add(a, b);
        let valid = f64x2_gt(total, zero);
        [a, b].map(|x| v128_bitselect(f64x2_div(x, total), half, valid))
    }

    pub(in super::super) fn normalize_binary(source: &[f64], out: &mut [f64]) {
        for (row, dst) in source
            .as_chunks::<2>()
            .0
            .iter()
            .zip(out.as_chunks_mut::<2>().0)
        {
            store(dst, binary_policy(load(row)));
        }
    }

    #[inline]
    fn discount_regret(value: v128, positive: v128, negative: v128) -> v128 {
        let scale = v128_bitselect(positive, negative, f64x2_ge(value, f64x2_splat(0.0)));
        f64x2_mul(value, scale)
    }

    pub(super) fn binary_reaches(
        reach: &[f64],
        regrets: &mut [f64],
        average: &mut [f64],
        first: &mut [f64],
        second: &mut [f64],
        discount: Option<Discount>,
    ) {
        let factors = discount.map(vector_discount);
        let discount_average = discount.is_some_and(|d| d.average != 1.0);
        for (((w, regrets), average), (first, second)) in reach
            .as_chunks::<2>()
            .0
            .iter()
            .zip(regrets.as_chunks_mut::<4>().0)
            .zip(average.as_chunks_mut::<4>().0)
            .zip(
                first
                    .as_chunks_mut::<2>()
                    .0
                    .iter_mut()
                    .zip(second.as_chunks_mut::<2>().0),
            )
        {
            let regrets = regrets.as_chunks_mut::<2>().0;
            let left = load(&regrets[0]);
            let right = load(&regrets[1]);
            let [a, b] = binary_action_policy(left, right);
            let w = load(w);
            store(first, f64x2_mul(w, a));
            store(second, f64x2_mul(w, b));
            if let Some((positive, negative, avg)) = factors {
                let average = average.as_chunks_mut::<2>().0;
                store(&mut regrets[0], discount_regret(left, positive, negative));
                store(&mut regrets[1], discount_regret(right, positive, negative));
                if discount_average {
                    for row in average {
                        let discounted = f64x2_mul(load(row), avg);
                        store(row, discounted);
                    }
                }
            }
        }
        if reach.len() % 2 != 0 {
            let i = reach.len() - 1;
            let r = regrets.last_chunk_mut::<2>().unwrap();
            let avg = average.last_chunk_mut::<2>().unwrap();
            let original = load(r);
            let next = f64x2_mul(f64x2_splat(reach[i]), binary_policy(original));
            first[i] = f64x2_extract_lane::<0>(next);
            second[i] = f64x2_extract_lane::<1>(next);
            if let Some((positive, negative, factor)) = factors {
                store(r, discount_regret(original, positive, negative));
                if discount_average {
                    let discounted = f64x2_mul(load(avg), factor);
                    store(avg, discounted);
                }
            }
        }
    }

    pub(super) fn ternary_reaches(
        reach: &[f64],
        regrets: &mut [f64],
        average: &mut [f64],
        first: &mut [f64],
        second: &mut [f64],
        third: &mut [f64],
        discount: Option<Discount>,
    ) -> usize {
        let factors = discount.map(vector_discount);
        let discount_average = discount.is_some_and(|d| d.average != 1.0);
        for (((w, r), a), ((first, second), third)) in reach
            .as_chunks::<2>()
            .0
            .iter()
            .zip(regrets.as_chunks_mut::<6>().0)
            .zip(average.as_chunks_mut::<6>().0)
            .zip(
                first
                    .as_chunks_mut::<2>()
                    .0
                    .iter_mut()
                    .zip(second.as_chunks_mut::<2>().0)
                    .zip(third.as_chunks_mut::<2>().0),
            )
        {
            let original = load_ternary_pair(r);
            let [a_policy, b_policy, c_policy] = ternary_action_policy(original);
            let w = load(w);
            store(first, f64x2_mul(w, a_policy));
            store(second, f64x2_mul(w, b_policy));
            store(third, f64x2_mul(w, c_policy));
            if let Some((positive, negative, avg)) = factors {
                store_ternary_pair(r, original.map(|r| discount_regret(r, positive, negative)));
                if discount_average {
                    let discounted_average = load_ternary_pair(a).map(|a| f64x2_mul(a, avg));
                    store_ternary_pair(a, discounted_average);
                }
            }
        }
        reach.len() & !1
    }

    #[inline]
    fn vector_discount(d: Discount) -> (v128, v128, v128) {
        (
            f64x2_splat(d.positive),
            f64x2_splat(d.negative),
            f64x2_splat(d.average),
        )
    }

    fn discount_regret_tail(regrets: &mut [f64], factors: Discount) {
        for r in regrets {
            *r *= if *r >= 0.0 {
                factors.positive
            } else {
                factors.negative
            };
        }
    }

    fn discount_average(average: &mut [f64], factor: f64) {
        let scale = f64x2_splat(factor);
        let (pairs, tail) = average.as_chunks_mut::<2>();
        for pair in pairs {
            let discounted = f64x2_mul(load(pair), scale);
            store(pair, discounted);
        }
        for cell in tail {
            *cell *= factor;
        }
    }

    pub(in super::super) fn discount_rows(
        regrets: &mut [f64],
        average: &mut [f64],
        factors: Discount,
    ) {
        if factors.changes_regret() {
            let positive = f64x2_splat(factors.positive);
            let negative = f64x2_splat(factors.negative);
            let (pairs, tail) = regrets.as_chunks_mut::<2>();
            for pair in pairs {
                let discounted = discount_regret(load(pair), positive, negative);
                store(pair, discounted);
            }
            discount_regret_tail(tail, factors);
        }
        if factors.average != 1.0 {
            discount_average(average, factors.average);
        }
    }

    // The final walk reads the undiscounted policy. Use each original regret
    // for normalization and discount before moving to the next row.
    pub(super) fn normalize_and_discount(
        regrets: &mut [f64],
        average: &mut [f64],
        out: &mut [f64],
        actions: usize,
        factors: Discount,
    ) -> bool {
        debug_assert_eq!(regrets.len(), out.len());
        let positive = f64x2_splat(factors.positive);
        let negative = f64x2_splat(factors.negative);
        match actions {
            2 => {
                let (rows, tail) = regrets.as_chunks_mut::<2>();
                for (r, dst) in rows.iter_mut().zip(out.as_chunks_mut::<2>().0) {
                    let original = load(r);
                    store(dst, binary_policy(original));
                    store(r, discount_regret(original, positive, negative));
                }
                discount_regret_tail(tail, factors);
            }
            3 => {
                let (pairs, last) = regrets.as_chunks_mut::<6>();
                let (dest, tail) = out.as_chunks_mut::<6>();
                for (r, dst) in pairs.iter_mut().zip(dest) {
                    let original = load_ternary_pair(r);
                    store_ternary_pair(dst, ternary_policy(original));
                    let discounted = original.map(|r| discount_regret(r, positive, negative));
                    store_ternary_pair(r, discounted);
                }
                if !last.is_empty() {
                    normalize_ternary_tail(last, tail);
                    discount_regret_tail(last, factors);
                }
            }
            _ => return false,
        }
        if factors.average != 1.0 {
            discount_average(average, factors.average);
        }
        true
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
    pub(super) fn update_pairs<
        const ACTIONS: usize,
        const PAIR: usize,
        const HAS_POLICY: bool,
        const SCALE_FIRST: bool,
        const ACCUMULATE: bool,
    >(
        own: &[f64],
        policy: &[f64],
        [first, second, third]: [&[f64]; 3],
        first_scale: f64,
        regrets: &mut [f64],
        average: &mut [f64],
        value: &mut [f64],
        weights: &[f64],
        discount: Option<Discount>,
    ) -> usize {
        let zero = f64x2_splat(0.0);
        let first_scale = f64x2_splat(first_scale);
        let regret_factors = discount.filter(|d| d.changes_regret()).map(vector_discount);
        let average_factor = discount
            .filter(|d| d.average != 1.0)
            .map(|d| f64x2_splat(d.average));
        let weights = if ACTIONS == 3 {
            [
                f64x2(weights[0], weights[1]),
                f64x2(weights[2], weights[0]),
                f64x2(weights[1], weights[2]),
            ]
        } else {
            [f64x2(weights[0], weights[1]); 3]
        };
        let rows = policy.as_chunks::<PAIR>().0;
        for (i, (((&reach, (regrets, average)), value), ((a, b), c))) in own
            .as_chunks::<2>()
            .0
            .iter()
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
            .enumerate()
        {
            let load_cells = |cells: &[[f64; 2]]| {
                [
                    load(&cells[0]),
                    load(&cells[1]),
                    if ACTIONS == 3 { load(&cells[2]) } else { zero },
                ]
            };
            let regrets = regrets.as_chunks_mut::<2>().0;
            let original = load_cells(regrets);
            // Action-major policy is used for expected values. Hand-major
            // policy aligns with the stored average cells. Normalize in
            // action-major order to share each hand's denominator and mask.
            let (sigma, [policy_a, policy_b, policy_c]) = if HAS_POLICY {
                let [r0, r1, r2] = load_cells(rows[i].as_chunks::<2>().0);
                let policy = if ACTIONS == 3 {
                    [
                        i64x2_shuffle::<0, 3>(r0, r1),
                        i64x2_shuffle::<1, 2>(r0, r2),
                        i64x2_shuffle::<0, 3>(r1, r2),
                    ]
                } else {
                    [
                        i64x2_shuffle::<0, 2>(r0, r1),
                        i64x2_shuffle::<1, 3>(r0, r1),
                        zero,
                    ]
                };
                ([r0, r1, r2], policy)
            } else if ACTIONS == 3 {
                let policy = ternary_action_policy(original);
                (pack_ternary_policy(policy), policy)
            } else {
                let [a, b] = binary_action_policy(original[0], original[1]);
                (
                    [
                        i64x2_shuffle::<0, 2>(a, b),
                        i64x2_shuffle::<1, 3>(a, b),
                        zero,
                    ],
                    [a, b, zero],
                )
            };
            let a = if SCALE_FIRST {
                f64x2_mul(load(a), first_scale)
            } else {
                load(a)
            };
            let b = load(b);
            let reach = load(&reach);

            // Repack child values into hand-major layout for the regret cells.
            let first = f64x2_mul(a, policy_a);
            let second = f64x2_mul(b, policy_b);
            let expected = f64x2_add(f64x2_add(zero, first), second);
            let (expected, children) = if ACTIONS == 3 {
                let c = load(c);
                (
                    f64x2_add(expected, f64x2_mul(c, policy_c)),
                    [
                        i64x2_shuffle::<0, 2>(a, b),
                        i64x2_shuffle::<0, 3>(c, a),
                        i64x2_shuffle::<1, 3>(b, c),
                    ],
                )
            } else {
                (
                    expected,
                    [
                        i64x2_shuffle::<0, 2>(a, b),
                        i64x2_shuffle::<1, 3>(a, b),
                        zero,
                    ],
                )
            };
            let result = if ACCUMULATE {
                f64x2_add(load(value), expected)
            } else {
                expected
            };
            store(value, result);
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
            let average = average.as_chunks_mut::<2>().0;
            for k in 0..ACTIONS {
                let mut r = f64x2_add(
                    original[k],
                    f64x2_mul(f64x2_sub(children[k], expected_per_cell[k]), weights[k]),
                );
                let mut avg = f64x2_add(load(&average[k]), f64x2_mul(reach_per_cell[k], sigma[k]));
                if let Some((positive, negative, _)) = regret_factors {
                    r = discount_regret(r, positive, negative);
                }
                if let Some(factor) = average_factor {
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
    weights: &[f64],
    discount: Option<Discount>,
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
            *regret += (children[a * width + h] - expected) * weights[a];
            *average += reach * sigma;
        }
        if let Some(factors) = discount {
            super::discount(regrets, average, factors);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fixed_opponent_reaches_match_scalar_rows() {
        fn check<const ACTIONS: usize>() {
            let rows = [
                [0.0, -0.0, -1.0],
                [-0.0, 1.0, 0.0],
                [f64::from_bits(1), -0.0, 1.0],
                [-1.0, f64::MAX, 0.0],
                [1.0, 0.4, 2.0],
                [f64::MAX, f64::MAX, 0.0],
                [0.5, -0.25, 3.0],
            ];
            let reach = [1.0, 0.1, 0.3, 1e-300, 1.0, 0.0, 0.125];
            for discount in [
                None,
                Some(Discount {
                    positive: 0.625,
                    negative: 0.9,
                    average: 0.375,
                }),
            ] {
                let mut regrets: Vec<_> = rows
                    .iter()
                    .flat_map(|row| row[..ACTIONS].iter().copied())
                    .collect();
                let mut average = vec![0.25; regrets.len()];
                let [mut first, mut second, mut third] = [[f64::NAN; 7]; 3];
                fixed_opponent_reaches::<ACTIONS>(
                    &reach,
                    &mut regrets,
                    &mut average,
                    [&mut first, &mut second, &mut third],
                    discount,
                );
                let output = [first, second, third];
                for (i, row) in rows.iter().enumerate() {
                    let positive: [f64; ACTIONS] = std::array::from_fn(|a| row[a].max(0.0));
                    let total: f64 = positive.iter().sum();
                    for (a, next) in output[..ACTIONS].iter().enumerate() {
                        let sigma = if total > 0.0 {
                            positive[a] / total
                        } else {
                            1.0 / ACTIONS as f64
                        };
                        assert_eq!(next[i].to_bits(), (reach[i] * sigma).to_bits());
                    }
                }
            }
        }
        check::<2>();
        check::<3>();
    }

    #[test]
    fn fused_fixed_rows_match_staged_training() {
        fn check<const ACTIONS: usize, const PAIR: usize>() {
            let reach = [0.0, -0.0, 0.1, 0.3, 1e-300];
            let len = reach.len() * ACTIONS;
            let original: Vec<_> = [0.0, -0.0, 0.25, -0.5, 1.25, -0.125, 0.375]
                .into_iter()
                .cycle()
                .take(len)
                .collect();
            let initial_average = vec![0.25; len];
            let children: Vec<_> = (0..len).map(|i| (i as f64 - 3.0) * 0.1).collect();
            let weights = [0.5, 0.125, 1.0];
            let exact = |actual: &[f64], expected: &[f64]| {
                assert_eq!(actual.len(), expected.len());
                for (&actual, &expected) in actual.iter().zip(expected) {
                    assert_eq!(actual.to_bits(), expected.to_bits());
                }
            };
            for discount in [
                None,
                Some(Discount {
                    positive: 0.625,
                    negative: 0.9,
                    average: 0.375,
                }),
            ] {
                let mut policy = vec![0.0; len];
                RiverSolve::normalize(&original, &mut policy, ACTIONS);
                let (mut actual, mut actual_average) = (original.clone(), initial_average.clone());
                let (mut expected, mut expected_average) = (actual.clone(), actual_average.clone());
                let [mut first, mut second, mut third] = [[f64::NAN; 5]; 3];
                fixed_opponent_reaches::<ACTIONS>(
                    &reach,
                    &mut actual,
                    &mut actual_average,
                    [&mut first, &mut second, &mut third],
                    discount,
                );
                if let Some(factors) = discount {
                    super::super::discount(&mut expected, &mut expected_average, factors);
                }
                exact(&actual, &expected);
                exact(&actual_average, &expected_average);
                for (a, output) in [first, second, third][..ACTIONS].iter().enumerate() {
                    let next: Vec<_> = reach
                        .iter()
                        .zip(policy.chunks_exact(ACTIONS))
                        .map(|(w, sigma)| w * sigma[a])
                        .collect();
                    exact(output, &next);
                }

                actual.copy_from_slice(&original);
                expected.copy_from_slice(&original);
                actual_average.copy_from_slice(&initial_average);
                expected_average.copy_from_slice(&initial_average);
                let (mut actual_value, mut expected_value) = ([0.0; 5], [0.0; 5]);
                update_fixed_rows::<ACTIONS, PAIR, false>(
                    &reach,
                    &[],
                    &children,
                    &mut actual,
                    &mut actual_average,
                    &mut actual_value,
                    &weights,
                    discount,
                );
                update_fixed_rows::<ACTIONS, PAIR, true>(
                    &reach,
                    &policy,
                    &children,
                    &mut expected,
                    &mut expected_average,
                    &mut expected_value,
                    &weights,
                    discount,
                );
                exact(&actual, &expected);
                exact(&actual_average, &expected_average);
                exact(&actual_value, &expected_value);
            }
        }
        check::<2, 4>();
        check::<3, 6>();
    }
}
