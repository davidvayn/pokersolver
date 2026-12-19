//! Final fold/call nodes need no recursive child frames.
//! Both actions use the same opponent vector on our decision. On the
//! opponent's decision split reach once and sum the two terminal prices.
use super::super::discount;
use super::{scratch, Training};

impl Training<'_> {
    pub(super) fn final_pair(
        &mut self,
        id: usize,
        p: usize,
        own: &[f64],
        opponent: &[f64],
        value: &mut [f64],
        frame: &mut scratch::Frame,
    ) {
        let n = &self.nodes[id];
        let actor = n.state.to_act.unwrap() as usize;
        let width = own.len();
        let offset = n.offset - self.base;
        let len = 2 * self.game.spec.ranges[actor].len();
        let kernel = &self.hands[self.context_kernel[n.context]];
        let fold_pay = self.nodes[n.children[0]].payoffs[p];
        let call_pay = self.nodes[n.children[1]].payoffs[p];
        let regrets = &mut self.regrets[offset..offset + len];
        let average = &mut self.average[offset..offset + len];
        let masses = &mut frame.masses[..width];
        if actor != p && opponent.iter().all(|&w| w == 0.0) {
            value.fill(0.);
            if let Some(factors) = self.discount {
                discount(regrets, average, factors);
            }
            return;
        }
        let policy = &mut frame.policy[..len];
        super::normalize_rows(
            regrets,
            average,
            policy,
            2,
            if actor != p { self.discount } else { None },
        );
        if actor == p {
            let values = &mut frame.children[..2 * width];
            let (fold, call) = values.split_at_mut(width);
            kernel.fold_call_into(p, opponent, fold_pay[0], call_pay, fold, call, masses);
            super::update_fixed_rows::<2, 4>(
                own,
                policy,
                values,
                regrets,
                average,
                value,
                &n.regret_weights,
                self.discount,
            );
        } else {
            let fold = &mut frame.own[..opponent.len()];
            let call = &mut frame.other[..opponent.len()];
            for ((&[sf, sc], &w), (f, c)) in policy
                .as_chunks::<2>()
                .0
                .iter()
                .zip(opponent)
                .zip(fold.iter_mut().zip(call.iter_mut()))
            {
                *f = w * sf;
                *c = w * sc;
            }
            let child = &mut frame.children[..width];
            kernel.values_into(p, fold, fold_pay, false, value, masses);
            kernel.values_into(p, call, call_pay, true, child, masses);
            for (v, &c) in value.iter_mut().zip(child.iter()) {
                *v = (0.0 + *v) + c;
            }
        }
    }
}
