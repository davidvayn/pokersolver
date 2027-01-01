//! A fitted action prior with two public-state corrections. The detailed
//! pricing table supplies a baseline. Coarser tables adjust its scores for
//! prior-street betting and for the current distributions of both players.
use super::{
    context::{History, RangeStats},
    learned, Node,
};

const ACTIONS: usize = learned::ACTION_BINS + 1;
const MAX_ACTIONS: usize = learned::MAX_ACTIONS;
const SHOVE: usize = ACTIONS - 2;
const DEEP_SHOVE: usize = ACTIONS - 1;
const DEEP_WAGER_RATIO: f64 = 4.0;

// The base table keeps the original geometry and joint strengths. The two
// corrections pool neighboring stack/price/strength bins, avoiding a cross
// product of two sparse sources of information.
const BASE_GEOMETRIES: usize = 3 * 7 * 4 * 5;
const BASE_EQUITIES: usize = 16;
const BASE_PERCENTILES: usize = 12;
const BASE_ROW: usize = BASE_EQUITIES * BASE_PERCENTILES * ACTIONS;
const BASE_CELLS: usize = BASE_GEOMETRIES * BASE_ROW;
const COARSE_GEOMETRIES: usize = 3 * 7 * 3 * 3;
const COARSE_EQUITIES: usize = 8;
const COARSE_PERCENTILES: usize = 8;
const COARSE_ROW: usize = COARSE_EQUITIES * COARSE_PERCENTILES * ACTIONS;
const HISTORY_CLASSES: usize = 8;
const RANGE_CLASSES: usize = 16;
const HISTORY_CELLS: usize = COARSE_GEOMETRIES * HISTORY_CLASSES * COARSE_ROW;
const RANGE_CELLS: usize = COARSE_GEOMETRIES * RANGE_CLASSES * COARSE_ROW;
#[cfg(all(feature = "fit-policy", not(target_arch = "wasm32")))]
const TABLE_CELLS: usize = BASE_CELLS + HISTORY_CELLS + RANGE_CELLS;
const HEADER: &[u8; 4] = b"CP01";
// Every node queries one block from each table. Resolve the dictionary
// once per node, keeping the innermost hand loop free of indirection.
const BLOCKS: usize = BASE_GEOMETRIES + (HISTORY_CELLS + RANGE_CELLS) / COARSE_ROW;
const PAYLOAD: usize = HEADER.len() + 2 * BLOCKS;
pub(in crate::river) const MODEL: &[u8] = include_bytes!("conditioned-policy-v1.bin");

const fn block_start(model: &[u8], block: usize) -> usize {
    let pos = HEADER.len() + 2 * block;
    let units = u16::from_le_bytes([model[pos], model[pos + 1]]) as usize;
    PAYLOAD + units * COARSE_ROW
}

const fn valid_dictionary(model: &[u8]) -> bool {
    if !matches!(model, [b'C', b'P', b'0', b'1', ..])
        || model.len() < PAYLOAD
        || (model.len() - PAYLOAD) % COARSE_ROW != 0
    {
        return false;
    }
    let mut block = 0;
    while block < BLOCKS {
        let width = if block < BASE_GEOMETRIES {
            BASE_ROW
        } else {
            COARSE_ROW
        };
        if block_start(model, block) + width > model.len() {
            return false;
        }
        block += 1;
    }
    true
}

const _: () = assert!(valid_dictionary(MODEL));

pub(super) struct Features {
    offsets: [usize; 3],
    #[cfg(all(feature = "fit-policy", not(target_arch = "wasm32")))]
    fit_offsets: [usize; 3],
    classes: [u8; MAX_ACTIONS],
    shares: [f64; ACTIONS],
    risk: [f64; MAX_ACTIONS],
    #[cfg(all(feature = "fit-policy", not(target_arch = "wasm32")))]
    first: [bool; MAX_ACTIONS],
}

impl Features {
    pub(super) fn new(node: &Node, actor: usize, history: History, stats: RangeStats) -> Self {
        let geometry = learned::NodeFeatures::new(node, actor);
        let base = geometry.offset / learned::ACTION_BINS * ACTIONS;
        let state = &node.state;
        let street = state.board.len() - 3;
        let opponent = 1 - actor;
        let highest = state.street_bets[opponent].max(state.street_bets[actor]);
        let call = (highest - state.street_bets[actor]).min(state.stacks[actor]);
        let matched_pot = (state.pot() + call) as f64;
        let cap = (state.street_bets[actor] + state.stacks[actor])
            .min(state.street_bets[opponent] + state.stacks[opponent]);
        let price = call as f64 / matched_pot;
        let spr = cap.saturating_sub(highest) as f64 / matched_pot;
        // The original geometry orders the current betting history after the
        // street and before the four price and five stack bins.
        let betting = base / (BASE_ROW * 4 * 5) % 7;
        let coarse_price = usize::from(price > 0.23) + usize::from(price > 0.35);
        let coarse_spr = usize::from(spr > 1.6) + usize::from(spr > 7.0);
        let coarse = ((street * 7 + betting) * 3 + coarse_price) * 3 + coarse_spr;
        let history = BASE_CELLS
            + (coarse * HISTORY_CLASSES + history_class(history, street, actor)) * COARSE_ROW;
        let ranges = BASE_CELLS
            + HISTORY_CELLS
            + (coarse * RANGE_CLASSES + range_class(stats, actor)) * COARSE_ROW;

        let mut classes = geometry.actions;
        let mut risk = [1.0; MAX_ACTIONS];
        #[cfg(all(feature = "fit-policy", not(target_arch = "wasm32")))]
        let mut first = [false; MAX_ACTIONS];
        #[cfg(all(feature = "fit-policy", not(target_arch = "wasm32")))]
        let mut seen = [false; ACTIONS];
        let mut shares = [1.0; ACTIONS];
        shares[..learned::ACTION_BINS].copy_from_slice(&geometry.shares);
        for (a, action) in node.actions.iter().enumerate() {
            let cost = action.target.map_or(0.0, |target| {
                (target - state.street_bets[actor]) as f64 / matched_pot
            });
            if cost > DEEP_WAGER_RATIO {
                if usize::from(classes[a]) == SHOVE {
                    classes[a] = DEEP_SHOVE as u8;
                }
                // Reduce the probability of extrapolated sizes in
                // proportion to their additional exposure.
                risk[a] = DEEP_WAGER_RATIO / cost;
            }
            #[cfg(all(feature = "fit-policy", not(target_arch = "wasm32")))]
            {
                let class = usize::from(classes[a]);
                first[a] = !seen[class];
                seen[class] = true;
            }
        }
        Self {
            offsets: [
                block_start(MODEL, base / BASE_ROW),
                block_start(MODEL, BASE_GEOMETRIES + (history - BASE_CELLS) / COARSE_ROW),
                block_start(MODEL, BASE_GEOMETRIES + (ranges - BASE_CELLS) / COARSE_ROW),
            ],
            #[cfg(all(feature = "fit-policy", not(target_arch = "wasm32")))]
            fit_offsets: [base, history, ranges],
            classes,
            shares,
            risk,
            #[cfg(all(feature = "fit-policy", not(target_arch = "wasm32")))]
            first,
        }
    }

    #[inline]
    fn indices(offsets: [usize; 3], equity: f64, percentile: f64) -> [usize; 3] {
        let base = learned::strength_offset(equity, percentile) / learned::ACTION_BINS * ACTIONS;
        let eq = strength_bin(equity, COARSE_EQUITIES);
        let pct = strength_bin(percentile, COARSE_PERCENTILES);
        let coarse = (eq * COARSE_PERCENTILES + pct) * ACTIONS;
        [offsets[0] + base, offsets[1] + coarse, offsets[2] + coarse]
    }

    #[inline]
    pub(super) fn predict(&self, equity: f64, percentile: f64, row: &mut [f64]) {
        let [base, history, ranges] = Self::indices(self.offsets, equity, percentile);
        let base = model_row(base);
        let history = model_row(history);
        let ranges = model_row(ranges);
        let mut total = 0.0;
        for ((output, &class), &risk) in row.iter_mut().zip(&self.classes).zip(&self.risk) {
            let class = usize::from(class);
            let correction = f64::from(i32::from(history[class]) + i32::from(ranges[class]) - 256);
            let score = (f64::from(base[class]) + 0.60 * correction).max(0.0);
            // Encode square roots so tiny frequencies do not incur the
            // minimum step size of a linearly quantized probability.
            *output = (score * score + 0.01) * self.shares[class] * risk;
            total += *output;
        }
        let scale = total.recip();
        for value in row {
            *value *= scale;
        }
    }
}

#[inline]
fn model_row(offset: usize) -> &'static [u8; ACTIONS] {
    MODEL[offset..offset + ACTIONS].try_into().unwrap()
}

#[inline]
fn strength_bin(value: f64, bins: usize) -> usize {
    ((value * bins as f64) as usize).min(bins - 1)
}

fn history_class(history: History, street: usize, actor: usize) -> usize {
    let mut wagers = history.last_wager[..street]
        .iter()
        .enumerate()
        .rev()
        .filter(|(_, wager)| wager.kind != 0);
    let Some((i, last)) = wagers.next() else {
        return 0;
    };
    let seat = usize::from(last.seat) ^ actor;
    let earlier = wagers.next().map(|(_, wager)| wager.seat);
    if earlier.is_some_and(|older| older != last.seat) {
        7
    } else if last.ratio > 1.25
        || matches!(last.kind, 2 | 4)
        || history.first_wager[i].seat != last.seat
    {
        3 + seat
    } else if earlier.is_some() {
        5 + seat
    } else {
        1 + seat
    }
}

fn range_class(ranges: RangeStats, actor: usize) -> usize {
    let seat_class = |p: usize| {
        let seat = &ranges.seats[p];
        let shift = 0.60 * seat.equity_delta + 0.40 * seat.percentile_delta;
        if shift < -0.05 {
            0
        } else if shift > 0.05 {
            3
        } else {
            1 + usize::from(seat.mass_fraction < 0.20)
        }
    };
    4 * seat_class(actor) + seat_class(1 - actor)
}

#[cfg(all(feature = "fit-policy", not(target_arch = "wasm32")))]
mod training {
    use super::*;

    const STATE_HEADER: &[u8; 4] = b"CS01";
    const FOLD: usize = 0;
    const CALL: usize = 1;
    const CHECK: usize = 2;
    const FIRST_WAGER: usize = 3;

    #[derive(Clone, Copy, Default)]
    struct Cell {
        mass: f64,
        target: f64,
    }

    impl Cell {
        fn add(&mut self, sample: Self, weight: f64) {
            self.mass += weight * sample.mass;
            self.target += weight * sample.target;
        }

        fn frequency(self) -> f64 {
            (self.target / self.mass).clamp(0.0, 1.0)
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
            features: &Features,
            equity: f64,
            percentile: f64,
            policy: &[f64],
            weight: f64,
        ) {
            if weight <= 0.0 {
                return;
            }
            let indices = Features::indices(features.fit_offsets, equity, percentile);
            for ((&probability, &class), &first) in
                policy.iter().zip(&features.classes).zip(&features.first)
            {
                let class = usize::from(class);
                let sample = Cell {
                    mass: if first { weight } else { 0.0 },
                    target: probability * weight,
                };
                for offset in indices {
                    self.cells[offset + class].add(sample, 1.0);
                }
            }
        }

        pub(in crate::river::initialize) fn encode_state(&self) -> Vec<u8> {
            let mut data = Vec::with_capacity(STATE_HEADER.len() + TABLE_CELLS * 16);
            data.extend_from_slice(STATE_HEADER);
            for cell in &self.cells {
                data.extend_from_slice(&cell.mass.to_le_bytes());
                data.extend_from_slice(&cell.target.to_le_bytes());
            }
            data
        }

        pub(in crate::river::initialize) fn decode_state(bytes: &[u8]) -> Option<Self> {
            let bytes = bytes.strip_prefix(STATE_HEADER)?;
            if bytes.len() != TABLE_CELLS * 16 {
                return None;
            }
            let mut cells = Vec::with_capacity(TABLE_CELLS);
            for encoded in bytes.chunks_exact(16) {
                let mass = f64::from_le_bytes(encoded[..8].try_into().unwrap());
                let target = f64::from_le_bytes(encoded[8..].try_into().unwrap());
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
            let mut data = Vec::with_capacity(TABLE_CELLS);
            let (base, adjustments) = self.cells.split_at(BASE_CELLS);
            let (histories, ranges) = adjustments.split_at(HISTORY_CELLS);
            fit_base(base, &mut data);
            fit_corrections(histories, HISTORY_CLASSES, &mut data);
            fit_corrections(ranges, RANGE_CLASSES, &mut data);
            dictionary(&data)
        }
    }

    fn dictionary(dense: &[u8]) -> Vec<u8> {
        assert_eq!(dense.len(), TABLE_CELLS);
        let mut out = vec![0; PAYLOAD];
        out[..HEADER.len()].copy_from_slice(HEADER);
        let mut seen = std::collections::BTreeMap::new();
        let blocks = dense[..BASE_CELLS]
            .chunks_exact(BASE_ROW)
            .chain(dense[BASE_CELLS..].chunks_exact(COARSE_ROW));
        for (i, block) in blocks.enumerate() {
            let offset = seen.entry(block).or_insert_with(|| {
                let units = u16::try_from((out.len() - PAYLOAD) / COARSE_ROW).unwrap();
                out.extend_from_slice(block);
                units
            });
            let index = HEADER.len() + 2 * i;
            out[index..index + 2].copy_from_slice(&offset.to_le_bytes());
        }
        assert!(valid_dictionary(&out));
        out
    }

    #[test]
    fn dictionary_preserves_every_score_and_rejects_bad_offsets() {
        let mut dense = vec![128; TABLE_CELLS];
        dense[BASE_CELLS - 1] = 99;
        dense[BASE_CELLS + 10] = 189;
        dense[TABLE_CELLS - 1] = 17;
        let mut model = dictionary(&dense);
        assert!(model.len() < TABLE_CELLS / 10);
        for (i, block) in dense[..BASE_CELLS]
            .chunks_exact(BASE_ROW)
            .chain(dense[BASE_CELLS..].chunks_exact(COARSE_ROW))
            .enumerate()
        {
            let start = block_start(&model, i);
            assert_eq!(block, &model[start..start + block.len()]);
        }
        model[HEADER.len()..HEADER.len() + 2].fill(255);
        assert!(!valid_dictionary(&model));
    }

    fn pool(context: &[Cell], width: usize, pooled: &mut [Cell]) {
        pooled.fill(Cell::default());
        for exact in context.chunks_exact(width) {
            for (total, &cell) in pooled.iter_mut().zip(exact) {
                total.add(cell, 1.0);
            }
        }
    }

    fn smooth(table: &[Cell], index: usize, equities: usize, percentiles: usize) -> Cell {
        let equity_stride = percentiles * ACTIONS;
        let equity = index / equity_stride;
        let pct = index / ACTIONS % percentiles;
        let mut total = table[index];
        if equity > 0 {
            total.add(table[index - equity_stride], 0.16);
        }
        if equity + 1 < equities {
            total.add(table[index + equity_stride], 0.16);
        }
        if pct > 0 {
            total.add(table[index - ACTIONS], 0.16);
        }
        if pct + 1 < percentiles {
            total.add(table[index + ACTIONS], 0.16);
        }
        total
    }

    fn fit_base(base: &[Cell], data: &mut Vec<u8>) {
        let mut pooled = vec![Cell::default(); BASE_ROW];
        for (ctx, context) in base.chunks_exact(5 * BASE_ROW).enumerate() {
            pool(context, BASE_ROW, &mut pooled);
            let betting = ctx / 4 % 7;
            let price = ctx % 4;
            for table in context.chunks_exact(BASE_ROW) {
                for index in 0..BASE_ROW {
                    let class = index % ACTIONS;
                    let mut estimate = smooth(table, index, BASE_EQUITIES, BASE_PERCENTILES);
                    estimate.add(
                        smooth(&pooled, index, BASE_EQUITIES, BASE_PERCENTILES),
                        0.045,
                    );
                    if (FIRST_WAGER..SHOVE).contains(&class) {
                        if class > FIRST_WAGER {
                            estimate.add(table[index - 1], 0.0125);
                        }
                        if class + 1 < SHOVE {
                            estimate.add(table[index + 1], 0.0125);
                        }
                    }
                    let prior = prior_frequency(betting, price, index);
                    let probability = if estimate.mass > 0.0 {
                        0.995 * estimate.frequency() + 0.005 * prior
                    } else {
                        prior
                    };
                    data.push((255.0 * probability.sqrt()).round() as u8);
                }
            }
        }
    }

    fn fit_corrections(cells: &[Cell], classes: usize, data: &mut Vec<u8>) {
        let mut pooled = vec![Cell::default(); COARSE_ROW];
        for context in cells.chunks_exact(classes * COARSE_ROW) {
            pool(context, COARSE_ROW, &mut pooled);
            for table in context.chunks_exact(COARSE_ROW) {
                for index in 0..COARSE_ROW {
                    let sample = smooth(table, index, COARSE_EQUITIES, COARSE_PERCENTILES);
                    let marginal = smooth(&pooled, index, COARSE_EQUITIES, COARSE_PERCENTILES);
                    let delta = if sample.mass > 0.0 {
                        // Shrink a small history or range class to the
                        // observed marginal of the same pricing geometry.
                        let mut posterior = sample;
                        posterior.add(marginal, 0.035);
                        255.0 * (posterior.frequency().sqrt() - marginal.frequency().sqrt())
                    } else {
                        0.0
                    };
                    data.push((128.0 + delta.round().clamp(-120.0, 120.0)) as u8);
                }
            }
        }
    }

    fn prior_frequency(betting: usize, price: usize, index: usize) -> f64 {
        let eq = index / ACTIONS / BASE_PERCENTILES;
        let pct = index / ACTIONS % BASE_PERCENTILES;
        let class = index % ACTIONS;
        let equity = (eq as f64 + 0.5) / BASE_EQUITIES as f64;
        let rank = (pct as f64 + 0.5) / BASE_PERCENTILES as f64;
        let odds = [0.08, 0.205, 0.305, 0.43][price];
        let defend = (0.5 + (0.68 * equity + 0.32 * rank - odds - 0.14) / 0.23).clamp(0.0, 1.0);
        let tail = 0.10 + rank.powi(4) + 0.25 * (1.0 - rank).powi(5);
        match class {
            FOLD => 1.0 - defend,
            CALL => defend,
            CHECK => 0.52,
            SHOVE => 0.016 * tail,
            DEEP_SHOVE => 0.0002 + 0.003 * rank.powi(12),
            _ => {
                let scale = if betting >= 3 { 0.05 } else { 0.25 };
                scale * tail / (1 + class - FIRST_WAGER) as f64
            }
        }
    }
}

#[cfg(all(feature = "fit-policy", not(target_arch = "wasm32")))]
pub(super) use training::Trainer;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::river::{
        initialize::context::{SeatStats, Wager},
        RiverSolve,
    };

    #[test]
    fn fitted_actions_respond_to_the_line_and_each_players_range() {
        let fixtures: serde_json::Value =
            serde_json::from_str(include_str!("../../../../data/postflop/reference-v1.json"))
                .unwrap();
        let spec = serde_json::from_value(fixtures["fixtures"][0]["game"].clone()).unwrap();
        let solve = RiverSolve::new(spec, Default::default()).unwrap();
        let root = &solve.nodes[0];
        let actor = usize::from(root.state.to_act.unwrap());
        let neutral = SeatStats {
            equity: 0.5,
            percentile: 0.5,
            equity_delta: 0.0,
            percentile_delta: 0.0,
            mass_fraction: 1.0,
        };
        let strong = SeatStats {
            equity: 0.7,
            percentile: 0.8,
            equity_delta: 0.2,
            percentile_delta: 0.3,
            mass_fraction: 0.1,
        };
        // Hold pot, price, legal actions and hand strength fixed while
        // independently changing the previous bettor and the public reaches.
        let policies = |history, seats| {
            let features = Features::new(root, actor, history, RangeStats { seats });
            let mut probabilities = Vec::new();
            for eq in 0..BASE_EQUITIES {
                for pct in 0..BASE_PERCENTILES {
                    let mut row = vec![0.0; root.actions.len()];
                    features.predict(
                        (eq as f64 + 0.5) / BASE_EQUITIES as f64,
                        (pct as f64 + 0.5) / BASE_PERCENTILES as f64,
                        &mut row,
                    );
                    assert!(row.iter().all(|&p| p.is_finite() && p > 0.0));
                    assert!((row.iter().sum::<f64>() - 1.0).abs() < 1e-12);
                    probabilities.extend(row);
                }
            }
            probabilities
        };
        let empty = History::default();
        let mut bet = empty;
        let wager = Wager {
            seat: 0,
            ratio: 0.5,
            kind: 1,
        };
        bet.first_wager[1] = wager;
        bet.last_wager[1] = wager;
        let baseline = policies(empty, [neutral; 2]);
        for other in [
            policies(bet, [neutral; 2]),
            policies(empty, [strong, neutral]),
            policies(empty, [neutral, strong]),
        ] {
            assert!(other
                .iter()
                .zip(&baseline)
                .any(|(a, b)| (a - b).abs() > 1e-5));
        }
    }
}
