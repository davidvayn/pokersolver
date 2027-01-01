//! A fitted conditional action prior shared by native and WASM. Each row is
//! projected onto the current legal menu before regret and average initialization.
use super::Node;

const STREETS: usize = 3;
const HISTORIES: usize = 7;
const PRICE_BINS: usize = 4;
const SPR_BINS: usize = 5;
const EQUITY_BINS: usize = 16;
const PERCENTILE_BINS: usize = 12;
pub(super) const ACTION_BINS: usize = 12;
const STRENGTH_CELLS: usize = EQUITY_BINS * PERCENTILE_BINS * ACTION_BINS;
const TABLE_CELLS: usize = STREETS * HISTORIES * PRICE_BINS * SPR_BINS * STRENGTH_CELLS;
const HEADER: &[u8; 4] = b"LP01";
pub(in crate::river) const MODEL: &[u8; HEADER.len() + TABLE_CELLS] =
    include_bytes!("learned-policy-v1.bin");
const _: () = assert!(matches!(MODEL, [b'L', b'P', b'0', b'1', ..]));
const UNIFORM_MIX: f64 = 0.02;

const FOLD: usize = 0;
const CALL: usize = 1;
const CHECK: usize = 2;
const FIRST_WAGER: usize = 3;
const SHOVE: usize = ACTION_BINS - 1;
// Two passive actions, a sixteen-slot size grid and the effective all-in.
pub(super) const MAX_ACTIONS: usize = 19;
const PRICE_LIMITS: [f64; PRICE_BINS - 1] = [0.16, 0.25, 0.36];
const SPR_LIMITS: [f64; SPR_BINS - 1] = [0.75, 2.0, 5.0, 12.0];
const WAGER_LIMITS: [f64; SHOVE - FIRST_WAGER - 1] = [0.25, 0.42, 0.60, 0.85, 1.12, 1.65, 2.50];

pub(super) struct NodeFeatures {
    pub(super) offset: usize,
    pub(super) actions: [u8; MAX_ACTIONS],
    #[cfg(all(feature = "fit-policy", not(target_arch = "wasm32")))]
    counts: [u8; ACTION_BINS],
    pub(super) shares: [f64; ACTION_BINS],
    uniform: f64,
}

impl NodeFeatures {
    pub(super) fn new(node: &Node, actor: usize) -> Self {
        let state = &node.state;
        let q = 1 - actor;
        let highest = state.street_bets[q].max(state.street_bets[actor]);
        let call = (highest - state.street_bets[actor]).min(state.stacks[actor]);
        let pot_after_call = (state.pot() + call) as f64;
        let target_cap = (state.street_bets[actor] + state.stacks[actor])
            .min(state.street_bets[q] + state.stacks[q]);
        let behind = target_cap.saturating_sub(highest) as f64;

        let street = state.board.len() - 3;
        // An unseen history uses the same seat, prior check, and raise stage.
        let history = match (call > 0, state.raises > 0, state.acted[q]) {
            (false, _, true) => 2,
            (false, _, false) => actor,
            (true, false, _) => 3 + actor,
            (true, true, _) => 5 + actor,
        };
        let price = bin(call as f64 / pot_after_call, &PRICE_LIMITS);
        let spr = bin(behind / pot_after_call, &SPR_LIMITS);
        let offset = context_offset(street, history, price, spr);
        let mut counts = [0; ACTION_BINS];
        let mut actions = [0; MAX_ACTIONS];
        for (slot, action) in actions.iter_mut().zip(&node.actions) {
            let class = match action.kind {
                "fold" => FOLD,
                "call" => CALL,
                "check" => CHECK,
                "bet" | "raise" => {
                    let target = action.target.expect("wager target");
                    if target == target_cap {
                        SHOVE
                    } else {
                        let increment = (target - highest) as f64;
                        FIRST_WAGER + bin(increment / pot_after_call, &WAGER_LIMITS)
                    }
                }
                _ => unreachable!("unknown betting action"),
            };
            *slot = class as u8;
            counts[class] += 1;
        }
        // A chart with two similar sizes shares the learned mass for their
        // class among both actions. Each size gets its own regrets and policy.
        let shares = counts.map(|count| 1.0 / f64::from(count.max(1)));
        Self {
            offset,
            actions,
            #[cfg(all(feature = "fit-policy", not(target_arch = "wasm32")))]
            counts,
            shares,
            uniform: UNIFORM_MIX / node.actions.len() as f64,
        }
    }

    #[inline]
    pub(super) fn predict(&self, equity: f64, percentile: f64, row: &mut [f64]) {
        let start = HEADER.len() + self.offset + strength_offset(equity, percentile);
        let scores = &MODEL[start..start + ACTION_BINS];
        let mut total = 0.0;
        for (score, &class) in row.iter_mut().zip(&self.actions) {
            let class = usize::from(class);
            *score = (f64::from(scores[class]) + 1.0) * self.shares[class];
            total += *score;
        }
        let scale = (1.0 - UNIFORM_MIX) / total;
        for score in row {
            *score = scale * *score + self.uniform;
        }
    }
}

fn bin(value: f64, limits: &[f64]) -> usize {
    limits.partition_point(|&limit| value > limit)
}

fn context_offset(street: usize, history: usize, price: usize, spr: usize) -> usize {
    (((street * HISTORIES + history) * PRICE_BINS + price) * SPR_BINS + spr) * STRENGTH_CELLS
}

#[inline]
pub(super) fn strength_offset(equity: f64, percentile: f64) -> usize {
    let eq = ((equity * EQUITY_BINS as f64) as usize).min(EQUITY_BINS - 1);
    let pct = ((percentile * PERCENTILE_BINS as f64) as usize).min(PERCENTILE_BINS - 1);
    (eq * PERCENTILE_BINS + pct) * ACTION_BINS
}

#[cfg(all(feature = "fit-policy", not(target_arch = "wasm32")))]
mod training {
    use super::*;

    const STATE_HEADER: &[u8; 4] = b"LS01";

    #[derive(Clone, Copy, Default)]
    struct Cell {
        mass: f64,
        target: f64,
    }

    impl Cell {
        fn add(&mut self, other: Self, scale: f64) {
            self.mass += scale * other.mass;
            self.target += scale * other.target;
        }
    }

    pub(in crate::river::initialize) struct Trainer {
        cells: Vec<Cell>,
    }

    impl Trainer {
        pub(in crate::river::initialize) fn new() -> Self {
            Self {
                cells: vec![Cell::default(); TABLE_CELLS],
            }
        }

        pub(in crate::river::initialize) fn observe(
            &mut self,
            node: &NodeFeatures,
            equity: f64,
            percentile: f64,
            policy: &[f64],
            weight: f64,
        ) {
            if weight <= 0.0 {
                return;
            }
            let start = node.offset + strength_offset(equity, percentile);
            let cells = &mut self.cells[start..start + ACTION_BINS];
            for (cell, &count) in cells.iter_mut().zip(&node.counts) {
                if count != 0 {
                    cell.mass += weight;
                }
            }
            for (&probability, &class) in policy.iter().zip(&node.actions) {
                cells[usize::from(class)].target += weight * probability;
            }
        }

        pub(in crate::river::initialize) fn encode_state(&self) -> Vec<u8> {
            let mut bytes = Vec::with_capacity(STATE_HEADER.len() + TABLE_CELLS * 16);
            bytes.extend_from_slice(STATE_HEADER);
            for cell in &self.cells {
                bytes.extend(cell.mass.to_le_bytes());
                bytes.extend(cell.target.to_le_bytes());
            }
            bytes
        }

        pub(in crate::river::initialize) fn decode_state(bytes: &[u8]) -> Option<Self> {
            let data = bytes.strip_prefix(STATE_HEADER)?;
            if data.len() != TABLE_CELLS * 16 {
                return None;
            }
            let mut cells = Vec::with_capacity(TABLE_CELLS);
            for cell in data.chunks_exact(16) {
                let mass = f64::from_le_bytes(cell[..8].try_into().unwrap());
                let target = f64::from_le_bytes(cell[8..].try_into().unwrap());
                if !mass.is_finite()
                    || !target.is_finite()
                    || mass < 0.0
                    || target < 0.0
                    || target > mass * (1.0 + 1e-8)
                {
                    return None;
                }
                cells.push(Cell { mass, target });
            }
            Some(Self { cells })
        }

        pub(in crate::river::initialize) fn finish(&self) -> Vec<u8> {
            let mut data = Vec::with_capacity(HEADER.len() + TABLE_CELLS);
            data.extend_from_slice(HEADER);
            for street in 0..STREETS {
                for history in 0..HISTORIES {
                    for price in 0..PRICE_BINS {
                        let start = context_offset(street, history, price, 0);
                        let end = start + SPR_BINS * STRENGTH_CELLS;
                        self.fit_context(&self.cells[start..end], history, price, &mut data);
                    }
                }
            }
            data
        }

        fn fit_context(&self, context: &[Cell], history: usize, price: usize, data: &mut Vec<u8>) {
            // Back off across SPR within the same street, betting history and
            // pot odds. Smooth adjacent strength bins before the backoff.
            let mut pooled = vec![Cell::default(); STRENGTH_CELLS];
            for table in context.chunks_exact(STRENGTH_CELLS) {
                for (total, &sample) in pooled.iter_mut().zip(table) {
                    total.add(sample, 1.0);
                }
            }
            for table in context.chunks_exact(STRENGTH_CELLS) {
                for eq in 0..EQUITY_BINS {
                    for pct in 0..PERCENTILE_BINS {
                        let start = (eq * PERCENTILE_BINS + pct) * ACTION_BINS;
                        for class in 0..ACTION_BINS {
                            let index = start + class;
                            let mut estimate = table[index];
                            let mut fallback = pooled[index];
                            for distance in [-1_isize, 1] {
                                if let Some(neighbor) = neighbor(eq, distance, EQUITY_BINS) {
                                    let i =
                                        (neighbor * PERCENTILE_BINS + pct) * ACTION_BINS + class;
                                    estimate.add(table[i], 0.17);
                                    fallback.add(pooled[i], 0.17);
                                }
                                if let Some(neighbor) = neighbor(pct, distance, PERCENTILE_BINS) {
                                    let i = (eq * PERCENTILE_BINS + neighbor) * ACTION_BINS + class;
                                    estimate.add(table[i], 0.17);
                                    fallback.add(pooled[i], 0.17);
                                }
                            }
                            estimate.add(fallback, 0.08);
                            // A small neighboring-size prior covers unseen,
                            // ordinary size configurations between teachers.
                            for distance in [-1_isize, 1] {
                                if (FIRST_WAGER..SHOVE).contains(&class) {
                                    if let Some(size) = class.checked_add_signed(distance) {
                                        if (FIRST_WAGER..SHOVE).contains(&size) {
                                            estimate.add(table[start + size], 0.025);
                                        }
                                    }
                                }
                            }
                            let prior = fallback_score(history, price, eq, pct, class);
                            let score = if estimate.mass > 0.0 {
                                0.98 * estimate.target / estimate.mass + 0.02 * prior
                            } else {
                                prior
                            };
                            data.push((255.0 * score.clamp(0.0, 1.0)).round() as u8);
                        }
                    }
                }
            }
        }
    }

    fn neighbor(value: usize, distance: isize, end: usize) -> Option<usize> {
        value
            .checked_add_signed(distance)
            .filter(|&index| index < end)
    }

    fn fallback_score(history: usize, price: usize, eq: usize, pct: usize, class: usize) -> f64 {
        let equity = (eq as f64 + 0.5) / EQUITY_BINS as f64;
        let rank = (pct as f64 + 0.5) / PERCENTILE_BINS as f64;
        let odds = [0.08, 0.205, 0.305, 0.43][price];
        let defend = (0.5 + (0.7 * equity + 0.3 * rank - odds - 0.16) / 0.27).clamp(0.0, 1.0);
        let tail = 0.10 + rank.powi(4) + 0.25 * (1.0 - rank).powi(5);
        let facing = history >= 3;
        match class {
            FOLD => 1.0 - defend,
            CALL => defend,
            CHECK => 0.55,
            SHOVE => 0.025 * tail,
            _ => {
                let scale = if facing { 0.055 } else { 0.24 };
                scale * tail / (1 + class - FIRST_WAGER) as f64
            }
        }
    }
}

#[cfg(all(feature = "fit-policy", not(target_arch = "wasm32")))]
pub(super) use training::Trainer;
