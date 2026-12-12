//! Benchmark-only admission of whole training updates. This is not a hard
//! preemption guarantee and does not change the public solver's overrun behavior.
use std::time::Duration;
pub struct WallBudget {
    total: Duration,
    reserve: Duration,
    longest: Duration,
    completed: u32,
    limit: u32,
}
impl WallBudget {
    pub fn new(total_ms: u64, reserve_ms: u64, limit: u32) -> Self {
        assert!((1..=300_000).contains(&total_ms));
        assert!(reserve_ms <= total_ms && limit > 0 && limit <= 8192);
        Self {
            total: Duration::from_millis(total_ms),
            reserve: Duration::from_millis(reserve_ms),
            longest: Duration::ZERO,
            completed: 0,
            limit,
        }
    }
    pub fn admit(&self, elapsed: Duration) -> bool {
        // The first update is an observed-cost probe. Later admissions use the
        // longest observed update +10%, not an optimistic recent minimum.
        self.completed < self.limit
            && elapsed.saturating_add(self.reserve) < self.total
            && elapsed
                .saturating_add(self.reserve)
                .saturating_add(self.longest)
                .saturating_add(self.longest / 10)
                <= self.total
    }
    pub fn observe(&mut self, elapsed: Duration) {
        self.longest = self.longest.max(elapsed);
        self.completed += 1;
    }
    pub fn total_ms(&self) -> u64 {
        self.total.as_millis() as u64
    }
    pub fn reserve_ms(&self) -> u64 {
        self.reserve.as_millis() as u64
    }
    pub fn longest_ms(&self) -> f64 {
        self.longest.as_secs_f64() * 1000.0
    }
    pub fn reason(&self) -> &'static str {
        if self.completed >= self.limit {
            "update-cap"
        } else {
            "wall-budget"
        }
    }
}
