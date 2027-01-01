//! Selective refresh of complete turn subtrees. A cached vector is a training
//! estimate only. Frozen profile and best responses always walk the full tree.
use super::{layout, FULL_HISTORIES, HANDS, TURNS};
use crate::river::{Discount, Hands};

const CAPACITY: usize = FULL_HISTORIES * TURNS;
const _: () = assert!(
    2 * CAPACITY * (HANDS * size_of::<f32>() + size_of::<History>()) + 4096
        <= layout::BLOCK_CACHE_BYTES as usize
);

// Keep the initial policy discovery and the final convergence phase dense.
// Update 44 seeds the first parity group after the rotating average window.
pub(super) const WARMUP: u32 = 43;
const FIRST: u32 = WARMUP + 1;
const END: u32 = 120;

#[derive(Clone, Copy)]
pub(super) struct Epoch(pub u32);

#[derive(Default)]
pub(super) struct Seat {
    histories: Vec<History>,
    values: Vec<f32>,
}

impl Seat {
    pub fn jobs(
        &mut self,
        count: usize,
        width: usize,
    ) -> impl Iterator<Item = (&mut History, &mut [f32])> {
        if self.histories.is_empty() {
            self.histories.resize_with(count, History::default);
            self.values = vec![f32::NAN; count * width];
        }
        debug_assert_eq!(self.histories.len(), count);
        debug_assert_eq!(self.values.len(), count * width);
        self.histories
            .iter_mut()
            .zip(self.values.chunks_exact_mut(width))
    }
}

#[derive(Default)]
pub(super) struct History {
    iteration: u32,
    visits: u32,
}

pub(super) struct Update<'a> {
    history: &'a mut History,
    cache: &'a mut [f32],
    pub refresh: bool,
    pub save: bool,
}

impl<'a> Update<'a> {
    pub fn new(
        Epoch(t): Epoch,
        history: &'a mut History,
        cache: &'a mut [f32],
        index: usize,
        rare: bool,
    ) -> Self {
        // Index is assigned in tree order, before parallel work scheduling.
        // Alternate opposite halves so no job can sit out two walks in a row.
        let even = (t as usize + index).is_multiple_of(2);
        Self {
            refresh: !rare || t <= FIRST || t >= END || even || history.iteration + 1 != t,
            save: even && (FIRST..END - 1).contains(&t),
            history,
            cache,
        }
    }

    pub fn replay(&self, kernel: &Hands, p: usize, opponent: &[f64], value: &mut [f64]) -> bool {
        kernel.masses_into(p, opponent, value);
        for (value, &cached) in value.iter_mut().zip(self.cache.iter()) {
            if *value > 0.0 {
                // Newly reachable hands must obtain a fresh continuation.
                if !cached.is_finite() {
                    return false;
                }
                *value *= f64::from(cached);
            }
        }
        true
    }

    pub fn discount(&mut self, Epoch(iteration): Epoch, mut factors: Discount) -> (Discount, f64) {
        self.history.visits += 1;
        // Regret matching uses the local count of actual updates.
        let t = f64::from(self.history.visits);
        let ramp = t / 16.0;
        let power = t * (1.0 + ramp * ramp);
        factors.positive = power / (power + 1.0);
        let previous = std::mem::replace(&mut self.history.iteration, iteration);
        if previous == 0 || previous + 1 == iteration {
            return (factors, 1.0);
        }
        // Age existing mass across both steps. Approximate the missed
        // contribution with today's reach under the still-frozen policy.
        debug_assert_eq!(previous + 2, iteration);
        let first = f64::from(previous + 1);
        factors.average = (first / (f64::from(iteration) + 1.0)).powi(3);
        let weight = 1.0 + (f64::from(iteration) / first).powi(3);
        (factors, weight)
    }

    pub fn record(&mut self, values: &[f64], masses: &[f64]) {
        for ((cached, &value), &mass) in self.cache.iter_mut().zip(values).zip(masses) {
            *cached = if mass > 0.0 {
                (value / mass) as f32
            } else {
                f32::NAN
            };
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_rare_jobs_with_a_fresh_cache_can_skip_once() {
        for index in 0..2 {
            let mut history = History::default();
            let mut cache = [f32::NAN; 2];
            let mut skipped = false;
            let mut count = 0;
            for t in 1..=END + 2 {
                assert!(Update::new(Epoch(t), &mut history, &mut cache, index, false).refresh);
                let mut job = Update::new(Epoch(t), &mut history, &mut cache, index, true);
                if !job.refresh {
                    assert!(!skipped && t > FIRST && t < END);
                    assert_eq!(job.cache[0], (t - 1) as f32);
                    assert!(job.cache[1].is_nan());
                    count += 1;
                    skipped = true;
                    continue;
                }
                let (_, weight) = job.discount(
                    Epoch(t),
                    Discount {
                        positive: 0.0,
                        negative: 0.0,
                        average: 0.0,
                    },
                );
                assert_eq!(weight > 1.0, skipped);
                if job.save {
                    job.record(&[f64::from(t), 0.0], &[1.0, 0.0]);
                }
                skipped = false;
            }
            assert!((37..=38).contains(&count));
        }
    }
}
