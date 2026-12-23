//! Final fold/call nodes need no recursive child frames.
//! Both actions use the same opponent vector on our decision. On the
//! opponent's decision split reach once and sum the two terminal prices.
use super::super::discount;
use super::{fixed_opponent_reaches, scratch, Training};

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
        if self.nodes[id].state.to_act == Some(p as u8) {
            self.final_pair_own::<false>(id, p, own, opponent, value, frame);
        } else {
            self.final_pair_opponent(id, p, opponent, value, frame);
        }
    }

    pub(super) fn final_pair_own<const ACCUMULATE: bool>(
        &mut self,
        id: usize,
        p: usize,
        own: &[f64],
        opponent: &[f64],
        value: &mut [f64],
        frame: &mut scratch::Frame,
    ) {
        let discount = self.own_discount();
        let n = &self.nodes[id];
        let width = own.len();
        let offset = n.offset - self.base;
        let len = 2 * width;
        let kernel = &self.hands[self.context_kernel[n.context]];
        let fold_pay = self.nodes[n.children[0]].payoffs[p][0];
        let call_pay = self.nodes[n.children[1]].payoffs[p];
        let regrets = &mut self.regrets[offset..offset + len];
        let average = &mut self.average[offset..offset + len];
        let masses = &mut frame.masses[..width];
        let (fold, call) = frame.children[..2 * width].split_at_mut(width);
        let (fold, scale): (&[f64], _) = if fold_pay != 0.0 && call_pay != [0.0; 3] {
            // Use the same masses as fold_call_into, and multiply by the fold
            // payoff while updating the row to avoid writing a separate value.
            masses.fill(0.0);
            kernel.values_into(p, opponent, call_pay, true, call, masses);
            let scale = if masses.iter().all(|&m| m == 0.0) {
                // A zero mass vector receives positive zero fold values,
                // including when the direct mass sum returned negative zero.
                masses.fill(0.0);
                1.0
            } else {
                fold_pay
            };
            (masses, scale)
        } else {
            kernel.fold_call_into(p, opponent, fold_pay, call_pay, fold, call, masses);
            (fold, 1.0)
        };
        super::update_fixed_action_values::<2, 4, false, true, ACCUMULATE>(
            own,
            &[],
            [fold, call, fold],
            scale,
            regrets,
            average,
            value,
            &n.regret_weights,
            discount,
        );
    }

    pub(super) fn final_pair_opponent(
        &mut self,
        id: usize,
        p: usize,
        opponent: &[f64],
        value: &mut [f64],
        frame: &mut scratch::Frame,
    ) {
        let factors = self.opponent_discount();
        let n = &self.nodes[id];
        let width = value.len();
        let offset = n.offset - self.base;
        let len = 2 * opponent.len();
        let regrets = &mut self.regrets[offset..offset + len];
        let average = &mut self.average[offset..offset + len];
        if opponent.iter().all(|&w| w == 0.0) {
            value.fill(0.);
            if let Some(factors) = factors {
                discount(regrets, average, factors);
            }
            return;
        }
        let fold = &mut frame.own[..opponent.len()];
        let call = &mut frame.other[..opponent.len()];
        fixed_opponent_reaches::<2>(opponent, regrets, average, [fold, call, &mut []], factors);
        let child = &mut frame.children[..width];
        let masses = &mut frame.masses[..width];
        let kernel = &self.hands[self.context_kernel[n.context]];
        let fold_pay = self.nodes[n.children[0]].payoffs[p];
        let call_pay = self.nodes[n.children[1]].payoffs[p];
        kernel.response_into(p, fold, call, fold_pay, call_pay, value, child, masses);
    }
}
