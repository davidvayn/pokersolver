//! Complete exact-card postflop DCFR. Each public history and private combo has its
//! own row. The average policy is frozen before evaluating or serving it.
#[cfg(test)]
mod codec;
mod compact;
pub mod expanded;
mod fast_evaluation;
mod initialize;
#[cfg(all(feature = "fit-policy", not(target_arch = "wasm32")))]
pub use initialize::teacher::{fit_conditioned_policy, fit_policy};
mod kernel;
mod layout;
#[cfg(feature = "parallel")]
mod parallel_eval;
mod policy_hash;
mod runout;
mod scratch;
mod selective_warm;
mod training;
mod tree;
mod view;
mod warm;
use crate::{
    game::{GameSpec, ValidatedGame},
    invalid,
    rules::{Phase, State},
    CoreError,
};
use kernel::{Hands, Support};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{collections::HashMap, sync::Arc};
use tree::Node;
pub use view::{RiverRow, RiverView};

pub const ALGORITHM: &str = "exact-river-dcfr-1.5-0-2-f64-v1";
pub const TURN_ALGORITHM: &str = "exact-turn-river-dcfr-1.5-0-2-f64-v1";
pub const FLOP_ALGORITHM: &str = "exact-flop-turn-river-dcfr-1.5-0-2-f64-v1";
pub const WIDE_FLOP_ALGORITHM: &str = "exact-flop-turn-river-weighted-dcfr-f64-v1";
pub const WIDE_FLOP_BATCHED_ALGORITHM: &str =
    "exact-flop-turn-river-weighted-dcfr-batched-f32x4-f64-v1";
pub const WIDE_FLOP_BATCHED_EXTENDED_ALGORITHM: &str =
    "exact-flop-turn-river-weighted-dcfr-batched-extended-f32x4-f64-v1";
pub const WARM_ALGORITHM: &str = "exact-flop-turn-river-dcfr-warm-f32x4-f64-v1";
pub const WIDE_FLOP_SEEDED_ALGORITHM: &str =
    "exact-flop-turn-river-weighted-dcfr-seeded-f32x4-f64-v1";
pub const WIDE_FLOP_CONDITIONED_ALGORITHM: &str =
    "exact-flop-turn-river-weighted-dcfr-conditioned-v1";
pub const WIDE_FLOP_LEARNED_ALGORITHM: &str = "exact-flop-turn-river-weighted-dcfr-learned-v1";
pub const WIDE_FLOP_ACTIVE_ALGORITHM: &str = "exact-flop-turn-river-weighted-dcfr-active-v1";
pub const WIDE_FLOP_CYCLE_ALGORITHM: &str = "exact-flop-turn-river-weighted-dcfr-cycle-v1";
pub const WIDE_FLOP_SELECTIVE_ALGORITHM: &str = "exact-flop-turn-river-weighted-dcfr-selective-v1";
pub const WIDE_FLOP_ADAPTIVE_ALGORITHM: &str = "exact-flop-turn-river-weighted-dcfr-adaptive-v1";
pub const WIDE_FLOP_PRIORITY_ALGORITHM: &str = "exact-flop-turn-river-weighted-dcfr-priority-v1";
pub const WIDE_FLOP_ACCELERATED_ALGORITHM: &str =
    "exact-flop-turn-river-weighted-dcfr-accelerated-v1";
pub const WIDE_FLOP_COMPACT_ALGORITHM: &str = "exact-flop-turn-river-weighted-dcfr-compact-v1";
pub const WIDE_FLOP_DENSE_ALGORITHM: &str = "exact-flop-turn-river-weighted-dcfr-dense-f64-v1";
pub const WIDE_FLOP_EXTENDED_ALGORITHM: &str =
    "exact-flop-turn-river-weighted-dcfr-extended-f64-v1";
pub const WIDE_FLOP_RUNOUT_ALGORITHM: &str = "exact-flop-turn-river-weighted-dcfr-runout-f64-v1";

#[derive(Clone, Copy, Debug, Default, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "kebab-case")]
pub enum TrainingSchedule {
    #[default]
    Classic,
    WideFlop,
    WideFlopRunout,
    WideFlopDense,
    WideFlopBatched,
    WideFlopBatchedExtended,
    WideFlopSeeded,
    WideFlopCompact,
    WideFlopAccelerated,
    WideFlopPriority,
    WideFlopAdaptive,
    WideFlopSelective,
    WideFlopCycle,
    WideFlopActive,
    WideFlopLearned,
    WideFlopConditioned,
    WideFlopExtended,
}
impl TrainingSchedule {
    // Each schedule keeps its original table limit because the chance walk
    // and the tables use different reduction orders.
    fn uses_tables(self, game: &ValidatedGame) -> bool {
        let limit = match self {
            Self::WideFlopRunout => runout::SMALL_WIDTH,
            Self::WideFlopDense | Self::WideFlopBatched => runout::DENSE_WIDTH,
            Self::WideFlopBatchedExtended | Self::WideFlopExtended | Self::WideFlopSeeded => {
                runout::MAX_WIDTH
            }
            _ => return false,
        };
        game.spec.ranges.iter().all(|r| r.len() <= limit)
    }

    fn batch_hand_limit(self) -> usize {
        match self {
            Self::WideFlopBatched => runout::DENSE_WIDTH,
            Self::WideFlopCompact
            | Self::WideFlopAccelerated
            | Self::WideFlopPriority
            | Self::WideFlopAdaptive
            | Self::WideFlopSelective
            | Self::WideFlopCycle
            | Self::WideFlopActive
            | Self::WideFlopLearned
            | Self::WideFlopConditioned => kernel::MAX_FULL_BATCH_HANDS.min(runout::COMPACT_WIDTH),
            Self::WideFlopBatchedExtended | Self::WideFlopSeeded => kernel::MAX_BATCH_HANDS,
            _ => 0,
        }
    }

    fn is_compact(self) -> bool {
        matches!(
            self,
            Self::WideFlopCompact
                | Self::WideFlopAccelerated
                | Self::WideFlopPriority
                | Self::WideFlopAdaptive
                | Self::WideFlopSelective
                | Self::WideFlopCycle
                | Self::WideFlopActive
                | Self::WideFlopLearned
                | Self::WideFlopConditioned
        )
    }

    fn adaptive_openings(self) -> bool {
        matches!(
            self,
            Self::WideFlopAdaptive
                | Self::WideFlopSelective
                | Self::WideFlopCycle
                | Self::WideFlopActive
                | Self::WideFlopLearned
                | Self::WideFlopConditioned
        )
    }

    fn prioritizes_rivers(self) -> bool {
        matches!(
            self,
            Self::WideFlopPriority
                | Self::WideFlopAdaptive
                | Self::WideFlopSelective
                | Self::WideFlopCycle
                | Self::WideFlopActive
                | Self::WideFlopLearned
                | Self::WideFlopConditioned
        )
    }

    fn is_batched(self) -> bool {
        self.batch_hand_limit() != 0
    }

    fn is_weighted(self) -> bool {
        self != Self::Classic
    }
}

#[derive(Clone, Copy)]
struct Discount {
    positive: f64,
    negative: f64,
    average: f64,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct SolveOptions {
    pub target_pot_fraction: f64,
    pub memory_budget_bytes: u64,
}
impl Default for SolveOptions {
    fn default() -> Self {
        Self {
            target_pot_fraction: 0.005,
            memory_budget_bytes: 536_870_912,
        }
    }
}
#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct SolveRequest {
    #[serde(default)]
    pub training_schedule: TrainingSchedule,
    pub game: GameSpec,
    #[serde(default)]
    pub options: SolveOptions,
}

#[derive(Clone, Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Quality {
    pub profile_value_bb: [f64; 2],
    pub best_response_value_bb: [f64; 2],
    pub response_gain_bb: [f64; 2],
    pub nash_conv_bb: f64,
    pub exploitability_bb: f64,
    pub starting_pot_bb: f64,
    pub requested_target_bb: f64,
    pub requested_pot_fraction: f64,
    pub attained_pot_fraction: f64,
    pub probability_residual: f64,
    pub conservation_residual_bb: f64,
    pub qualified: bool,
}
#[derive(Clone, Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Snapshot {
    pub schema_version: u32,
    pub algorithm: &'static str,
    pub game_key: String,
    pub strategy_key: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub warm_start: Option<(String, f64)>,
    pub iterations: u32,
    pub nodes: usize,
    pub geometry_nodes: u64,
    pub board_contexts: usize,
    pub board_kernels: usize,
    pub layout: &'static str,
    pub combo_action_cells: usize,
    pub estimated_peak_bytes: u64,
    pub ev_basis: &'static str,
    pub quality: Quality,
}
#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct SolvePlan {
    pub schema_version: u32,
    pub game_key: String,
    pub estimated_peak_bytes: u64,
    pub memory_budget_bytes: u64,
    pub fits: bool,
    pub worker_threads: usize,
    pub combo_action_cells_upper_bound: u64,
    pub public_nodes_upper_bound: u64,
    pub maximum_private_rows: usize,
}
pub struct RiverSolve {
    schedule: TrainingSchedule,
    pub(super) game: ValidatedGame,
    nodes: Vec<Node>,
    boards: Vec<Vec<u8>>,
    hands: Vec<Hands>,
    context_kernel: Vec<usize>,
    training_runouts: Option<runout::Runouts>,
    packed: Option<training::PackedTables>,
    regrets: Vec<f64>,
    average: Vec<f64>,
    iterations: u32,
    training_finished: bool,
    warm_regrets: Vec<f32>,
    selective_warm: Option<selective_warm::SelectiveWarm>,
    warm_start: Option<(String, f64)>,
    estimate: u64,
    snapshot: Option<Snapshot>,
    profile_action_values: Vec<scratch::ProfileActionValues>,
    options: SolveOptions,
    geometry_nodes: u64,
    scratch: Vec<scratch::Frame>,
    parallel_scratch: Vec<scratch::ParallelFrame>,
}
impl RiverSolve {
    fn request(json: &str) -> Result<SolveRequest, CoreError> {
        if json.len() > crate::game::MAX_REQUEST_BYTES {
            return Err(invalid("request-size", "river request exceeds 1MiB"));
        }
        let request: SolveRequest =
            serde_json::from_str(json).map_err(|e| invalid("request", e.to_string()))?;
        if request.training_schedule.is_weighted() && request.game.board.len() != 3 {
            return Err(invalid("schedule", "wide-flop requires a flop root"));
        }
        Ok(request)
    }
    pub fn from_json(json: &str) -> Result<Self, CoreError> {
        let request = Self::request(json)?;
        Self::with_schedule(request.game, request.options, request.training_schedule)
    }
    fn prepare(
        spec: GameSpec,
        options: &SolveOptions,
        workers: usize,
        schedule: TrainingSchedule,
    ) -> Result<(ValidatedGame, crate::memory::MemoryPlan, u64), CoreError> {
        if !options.target_pot_fraction.is_finite()
            || options.target_pot_fraction <= 0.0
            || options.target_pot_fraction > 0.02
        {
            return Err(invalid(
                "accuracy",
                "target must be positive and no looser than 2% of starting pot",
            ));
        }
        if !(16_777_216..=4_000_000_000).contains(&options.memory_budget_bytes) {
            return Err(invalid(
                "memory-budget",
                "explicit budget must be between 16MiB and 4GB",
            ));
        }
        let game = spec.validate()?;
        let census = crate::memory::estimate(&game);
        if schedule.is_compact() {
            let estimate = layout::compact_peak(&game, &census, workers, schedule)?;
            return Ok((game, census, estimate));
        }
        let mut estimate = layout::peak(&game, &census, workers)?;
        if schedule == TrainingSchedule::WideFlopSeeded {
            // The temporary strength tables are dropped before the average
            // table is allocated. An all-in tree can have very few rows.
            let extra = initialize::scratch_bytes(&game).saturating_sub(census.retained_cells * 8);
            estimate = estimate
                .checked_add(extra)
                .ok_or_else(|| invalid("memory-budget", "initial regret estimate overflowed"))?;
        }
        if schedule.uses_tables(&game) {
            let widths = game.spec.ranges.each_ref().map(Vec::len);
            estimate = runout::peak(widths, census.tree_nodes)
                .and_then(|extra| estimate.checked_add(extra))
                .ok_or_else(|| invalid("memory-budget", "runout matrix estimate overflowed"))?;
        }
        if schedule.is_batched() {
            let row_cells = game.spec.ranges.iter().map(Vec::len).max().unwrap() as u64
                * census.widths.iter().copied().max().unwrap() as u64;
            // All lanes can retain terminal scratch while validating the frozen policy.
            estimate = policy_hash::parallel_scratch_bytes(census.tree_nodes, row_cells, workers)
                .and_then(|extra| extra.checked_add(kernel::batch_scratch_bytes(workers)))
                .and_then(|extra| extra.checked_add(kernel::BATCH_INDEX_RESERVE))
                .and_then(|extra| estimate.checked_add(extra))
                .ok_or_else(|| {
                    invalid("memory-budget", "frozen-policy hash estimate overflowed")
                })?;
        }
        Ok((game, census, estimate))
    }
    pub fn plan(json: &str, workers: usize) -> Result<SolvePlan, CoreError> {
        if workers != 0 && workers != 4 && workers != 8 && workers != 10 {
            return Err(invalid(
                "threads",
                "compute lanes must be 0 (serial), 4, 8 or 10",
            ));
        }
        let request = Self::request(json)?;
        let (game, census, estimate) = Self::prepare(
            request.game,
            &request.options,
            workers,
            request.training_schedule,
        )?;
        Ok(SolvePlan {
            schema_version: 1,
            game_key: game.key,
            estimated_peak_bytes: estimate,
            memory_budget_bytes: request.options.memory_budget_bytes,
            fits: estimate <= request.options.memory_budget_bytes,
            worker_threads: workers,
            combo_action_cells_upper_bound: census.retained_cells,
            public_nodes_upper_bound: census.tree_nodes,
            maximum_private_rows: game.spec.ranges.iter().map(Vec::len).max().unwrap(),
        })
    }
    pub fn new(spec: GameSpec, options: SolveOptions) -> Result<Self, CoreError> {
        Self::with_schedule(spec, options, TrainingSchedule::Classic)
    }
    fn with_schedule(
        spec: GameSpec,
        options: SolveOptions,
        schedule: TrainingSchedule,
    ) -> Result<Self, CoreError> {
        let workers = layout::workers();
        let (game, census, estimate) = Self::prepare(spec, &options, workers, schedule)?;
        if estimate > options.memory_budget_bytes {
            return Err(invalid("memory-budget",format!("projected {estimate} bytes exceeds explicit budget {}; no actions or hands were removed",options.memory_budget_bytes)));
        }
        let capacity = usize::try_from(census.tree_nodes).map_err(|_| {
            invalid(
                "tree-limit",
                "public-node bound exceeds target address space",
            )
        })?;
        let (nodes, boards, cells) = tree::build(&game, capacity, schedule)?;
        if cells as u64 > census.retained_cells || nodes.len() as u64 > census.tree_nodes {
            return Err(invalid(
                "memory-budget",
                "constructed tree exceeds its preflight bounds",
            ));
        }
        let mut support = Support::new(&game);
        support.batched = schedule.is_batched();
        let compact = schedule.is_compact();
        support.full_index = compact;
        if schedule.uses_tables(&game) {
            support.extra_index_bytes_per_hand =
                runout::extra_index_bytes(game.spec.ranges.each_ref().map(Vec::len));
        }
        let support = Arc::new(support);
        let mut cache = HashMap::new();
        let mut hands = Vec::new();
        // Session-local exact board-set cache, not a suit/policy symmetry. The
        // ordered contexts and all history-specific policy rows remain separate.
        let context_kernel: Vec<usize> = boards
            .iter()
            .map(|b| {
                let mask = b.iter().fold(0u64, |m, c| m | (1u64 << c));
                *cache.entry(mask).or_insert_with(|| {
                    let id = hands.len();
                    hands.push(Hands::new(support.clone(), b));
                    id
                })
            })
            .collect();
        let training_runouts = if compact {
            runout::Runouts::compile_compact(&game, &nodes, &boards, &hands, &context_kernel)
        } else if schedule.uses_tables(&game) {
            runout::Runouts::compile(&game, &nodes, &boards, &hands, &context_kernel)
        } else {
            None
        };
        let array = || -> Result<Vec<f64>, CoreError> {
            if compact {
                return Ok(Vec::new());
            }
            let mut v = Vec::new();
            v.try_reserve_exact(cells)
                .map_err(|_| invalid("allocation", "unable to allocate bounded river tables"))?;
            v.resize(cells, 0.0);
            Ok(v)
        };
        let rows = game.spec.ranges.iter().map(Vec::len).max().unwrap();
        let mut scratch = scratch::frames(&nodes, rows, workers > 0);
        let mut parallel_scratch = scratch::parallel_frames(&nodes, rows, workers);
        let packed = if compact {
            Some(training::PackedTables::new(
                &game,
                &nodes,
                &boards,
                &hands,
                &context_kernel,
                cells,
                workers,
                schedule,
                &mut scratch,
                &mut parallel_scratch,
            )?)
        } else {
            None
        };
        let mut regrets = array()?;
        if schedule == TrainingSchedule::WideFlopSeeded {
            initialize::seed(
                &game,
                &nodes,
                &boards,
                &hands,
                &context_kernel,
                &mut regrets,
            );
        }
        Ok(Self {
            schedule,
            game,
            nodes,
            boards,
            hands,
            context_kernel,
            training_runouts,
            packed,
            regrets,
            average: array()?,
            iterations: 0,
            training_finished: false,
            warm_regrets: Vec::new(),
            selective_warm: None,
            warm_start: None,
            estimate,
            snapshot: None,
            profile_action_values: Vec::new(),
            options,
            geometry_nodes: census.visited_histories,
            scratch,
            parallel_scratch,
        })
    }
    pub fn game_key(&self) -> &str {
        &self.game.key
    }
    pub fn iterations(&self) -> u32 {
        self.iterations
    }
    fn node_state(&self, id: usize) -> State {
        let mut state = self.nodes[id].state.clone();
        state.board = self.boards[self.nodes[id].context].clone();
        state
    }
    fn kernel(&self, context: usize) -> &Hands {
        &self.hands[self.context_kernel[context]]
    }
    fn priors(&self, p: usize) -> Vec<f64> {
        self.game.spec.ranges[p].iter().map(|r| r.weight).collect()
    }
    // Keep addition and per-action division in canonical order. Fixed widths
    // let the compiler unroll the common check/bet and fold/call/raise rows.
    #[inline]
    fn normalize(source: &[f64], out: &mut [f64], count: usize) {
        #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
        #[inline]
        fn fixed<const N: usize>(source: &[f64], out: &mut [f64]) {
            for (row, dst) in source
                .as_chunks::<N>()
                .0
                .iter()
                .zip(out.as_chunks_mut::<N>().0)
            {
                let positive = row.map(|x| x.max(0.0));
                let sum = positive.iter().sum::<f64>();
                *dst = if sum > 0.0 {
                    positive.map(|x| x / sum)
                } else {
                    [1.0 / N as f64; N]
                };
            }
        }
        match count {
            #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
            2 => training::simd::normalize_binary(source, out),
            #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
            2 => fixed::<2>(source, out),
            #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
            3 => training::simd::normalize_ternary(source, out),
            #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
            3 => fixed::<3>(source, out),
            _ => {
                for (row, dst) in source.chunks_exact(count).zip(out.chunks_exact_mut(count)) {
                    let total: f64 = row.iter().map(|v| v.max(0.0)).sum();
                    for (d, v) in dst.iter_mut().zip(row) {
                        *d = if total > 0.0 {
                            v.max(0.0) / total
                        } else {
                            1.0 / count as f64
                        };
                    }
                }
            }
        }
    }
    fn averages(&self) -> policy_hash::Averages<'_> {
        match &self.packed {
            Some(packed) => policy_hash::Averages::Compact(&packed.average, &packed.scales),
            None => policy_hash::Averages::Dense(&self.average),
        }
    }
    fn average_policy(&self, id: usize) -> Vec<f64> {
        let node = &self.nodes[id];
        let length =
            node.actions.len() * self.game.spec.ranges[node.state.to_act.unwrap() as usize].len();
        let mut policy = vec![0.0; length];
        self.averages().policy(id, node, &mut policy);
        policy
    }
    /// Optionally keep a compact, immutable copy for a compatible expansion.
    /// The original solve stays qualified and cannot be stepped again.
    pub fn freeze_for_expansion(&mut self) -> Result<(), CoreError> {
        if !self.training_finished
            && self.schedule == TrainingSchedule::WideFlopSeeded
            && self.warm_start.is_none()
            && self.estimate + (self.regrets.len() * size_of::<f32>()) as u64
                <= self.options.memory_budget_bytes
        {
            self.qualified_snapshot()?;
            if self
                .warm_regrets
                .try_reserve_exact(self.regrets.len())
                .is_ok()
            {
                self.warm_regrets
                    .extend(self.regrets.iter().map(|&value| value as f32));
            }
        }
        self.finish_training()
    }

    pub fn has_warm_regrets(&self) -> bool {
        !self.warm_regrets.is_empty()
    }

    pub fn release_warm_regrets(&mut self) {
        self.warm_regrets = Vec::new();
    }

    /// Release training-only allocations after the current policy qualifies.
    /// The session keeps its frozen strategy and can still check and serve it.
    pub fn finish_training(&mut self) -> Result<(), CoreError> {
        if self.training_finished {
            return Ok(());
        }
        self.qualified_snapshot()?;
        self.regrets = Vec::new();
        self.training_runouts = None;
        if let Some(packed) = &mut self.packed {
            packed.finish_training();
        }
        for worker in &mut self.parallel_scratch {
            worker.frames = Vec::new();
            worker.own = Vec::new();
        }
        self.selective_warm = None;
        self.training_finished = true;
        Ok(())
    }
    /// Bounded batch; the adapter yields between batches. Worker termination can
    /// also interrupt construction/evaluation without waiting for this method.
    pub fn step(&mut self, count: u32) -> Result<(), CoreError> {
        if self.training_finished {
            return Err(invalid(
                "training-finished",
                "the session has released its training state",
            ));
        }
        if count == 0
            || count > 64
            || self
                .iterations
                .checked_add(count)
                .is_none_or(|n| n > 10_000_000)
        {
            return Err(invalid(
                "iterations",
                "batch must be 1..64 and total <=10 million",
            ));
        }
        self.snapshot = None;
        self.profile_action_values.clear();
        let mut scratch = std::mem::take(&mut self.scratch);
        let mut value = vec![0.0; self.game.spec.ranges.iter().map(Vec::len).max().unwrap()];
        let priors = [self.priors(0), self.priors(1)];
        let ones = vec![1.0; value.len()];
        for _ in 0..count {
            let t = (self.iterations + 1) as f64;
            // Start with approximately linear discount power to forget the
            // transient opening strategies. Retain more positive regret once
            // the wager responses have settled. Use identical f64 operations
            // across platforms, without a fractional variable exponent.
            let power = if matches!(
                self.schedule,
                TrainingSchedule::WideFlopRunout
                    | TrainingSchedule::WideFlopDense
                    | TrainingSchedule::WideFlopBatched
                    | TrainingSchedule::WideFlopBatchedExtended
                    | TrainingSchedule::WideFlopSeeded
                    | TrainingSchedule::WideFlopCompact
                    | TrainingSchedule::WideFlopAccelerated
                    | TrainingSchedule::WideFlopPriority
                    | TrainingSchedule::WideFlopAdaptive
                    | TrainingSchedule::WideFlopSelective
                    | TrainingSchedule::WideFlopCycle
                    | TrainingSchedule::WideFlopActive
                    | TrainingSchedule::WideFlopLearned
                    | TrainingSchedule::WideFlopConditioned
                    | TrainingSchedule::WideFlopExtended
            ) {
                let scaled = t / 16.0;
                t * (1.0 + scaled * scaled)
            } else {
                t * t.sqrt()
            };
            let linear = t / (t + 1.0);
            let factors = Discount {
                positive: power / (power + 1.0),
                negative: if self.schedule.is_weighted() {
                    0.9
                } else {
                    0.5
                },
                // Cubic averaging gives slightly more weight to earlier
                // policies when river opening values are refreshed in place.
                average: if self.schedule.adaptive_openings() {
                    linear.powi(3)
                } else if self.schedule.is_weighted() {
                    linear.powi(4)
                } else {
                    linear.powi(2)
                },
            };
            if self.iterations < 48 && self.selective_warm_step(&mut scratch, factors) {
                self.iterations += 1;
                continue;
            }
            for p in 0..2 {
                if let Some(packed) = &mut self.packed {
                    // Regret matching normalizes only positive entries, all
                    // multiplied by the same factor. Apply both discounts
                    // before quantization so each cell is written just once.
                    packed.train(
                        &self.game,
                        &self.nodes,
                        &self.hands,
                        &self.context_kernel,
                        self.training_runouts.as_ref(),
                        p,
                        &ones[..priors[p].len()],
                        &priors[1 - p],
                        &mut value[..priors[p].len()],
                        &mut scratch,
                        &mut self.parallel_scratch,
                        factors,
                        matches!(
                            self.schedule,
                            TrainingSchedule::WideFlopSelective
                                | TrainingSchedule::WideFlopCycle
                                | TrainingSchedule::WideFlopActive
                                | TrainingSchedule::WideFlopLearned
                                | TrainingSchedule::WideFlopConditioned
                        )
                        .then_some(self.iterations + 1),
                    );
                    continue;
                }
                // Preserve the original discount order for dense replays.
                self.train(
                    0,
                    p,
                    &ones[..priors[p].len()],
                    &priors[1 - p],
                    &mut value[..priors[p].len()],
                    &mut scratch,
                    (p == 1).then_some(factors),
                    (p == 0 && self.schedule.is_batched()).then_some(factors.average),
                );
            }
            self.iterations += 1;
        }
        self.scratch = scratch;
        Ok(())
    }
    fn train(
        &mut self,
        id: usize,
        p: usize,
        own: &[f64],
        opponent: &[f64],
        value: &mut [f64],
        scratch: &mut [scratch::Frame],
        discount: Option<Discount>,
        early_average: Option<f64>,
    ) {
        training::Training {
            discount,
            owner_only: early_average.map(|average| Discount {
                positive: 1.0,
                negative: 1.0,
                average,
            }),
            game: &self.game,
            nodes: &self.nodes,
            hands: &self.hands,
            context_kernel: &self.context_kernel,
            runouts: self.training_runouts.as_ref(),
            batch_hand_limit: self.schedule.batch_hand_limit(),
            regrets: &mut self.regrets,
            average: &mut self.average,
            base: 0,
        }
        .train(
            id,
            p,
            own,
            opponent,
            value,
            scratch,
            if self.parallel_scratch.is_empty() {
                None
            } else {
                Some(&mut self.parallel_scratch)
            },
        );
    }
    pub(super) fn evaluate(&self, id: usize, p: usize, opponent: &[f64]) -> Vec<f64> {
        // Views evaluate arbitrary descendants, not a new depth-zero game.
        // Lazy policy scratch widths belong to the actual public-tree depth.
        let mut scratch = scratch::evaluation(&self.scratch[self.nodes[id].depth..], false);
        let mut value = vec![0.0; self.game.spec.ranges[p].len()];
        self.evaluate_into::<false>(id, p, opponent, &mut [], &mut value, &mut scratch, None);
        value
    }
    fn evaluate_into<const CERTIFYING: bool>(
        &self,
        id: usize,
        p: usize,
        opponent: &[f64],
        response: &mut [f64],
        value: &mut [f64],
        scratch: &mut [scratch::EvalFrame],
        mut parallel: Option<&mut [scratch::ParallelFrame]>,
    ) {
        let n = &self.nodes[id];
        if CERTIFYING
            && n.river_block
            && matches!(
                self.schedule,
                TrainingSchedule::WideFlopActive
                    | TrainingSchedule::WideFlopLearned
                    | TrainingSchedule::WideFlopConditioned
                    | TrainingSchedule::WideFlopCycle
                    | TrainingSchedule::WideFlopSelective
            )
            && self.evaluate_river_block(id, p, opponent, response, value, scratch)
        {
            return;
        }
        if CERTIFYING && n.state.phase == Phase::Chance && n.offset == n.end_offset {
            // On a forced flop runout the cycle layout already holds exact
            // win/loss and (where needed) tie counts for all ordered deals.
            // Reprice them in f64 against this particular opponent reach.
            // There are no choices below this point for either player.
            let priced = matches!(
                self.schedule,
                TrainingSchedule::WideFlopCycle
                    | TrainingSchedule::WideFlopActive
                    | TrainingSchedule::WideFlopLearned
                    | TrainingSchedule::WideFlopConditioned
            ) && n.state.board.len() == 3
                && self.training_runouts.as_ref().is_some_and(|runouts| {
                    runouts.values_at(id, p, opponent, value, self.kernel(n.context))
                });
            if !priced {
                self.evaluate_into::<false>(id, p, opponent, &mut [], value, scratch, parallel);
            }
            response.copy_from_slice(value);
            return;
        }
        let (frame, tail) = scratch.split_first_mut().expect("bounded tree depth");
        if n.state.phase != Phase::Chance && n.state.phase != Phase::Decision {
            self.kernel(n.context).values_into(
                p,
                opponent,
                n.payoffs[p],
                n.state.phase == Phase::Showdown,
                value,
                &mut frame.masses[..value.len()],
            );
            if CERTIFYING {
                response.copy_from_slice(value);
            }
            return;
        }
        value.fill(0.0);
        if opponent.iter().all(|w| *w == 0.0) {
            response.fill(0.0);
            return;
        }
        let width = value.len();
        let reach = &mut frame.other[..opponent.len()];
        let child_response_width = if CERTIFYING { width } else { 0 };
        if n.state.phase == Phase::Chance {
            response.fill(0.0);
            let chance = (48 - n.state.board.len()) as f64;
            // Every card uses the same division before applying its blockers.
            let weighted = &mut frame.masses[..opponent.len()];
            for (weighted, &reach) in weighted.iter_mut().zip(opponent) {
                *weighted = reach / chance;
            }
            #[cfg(feature = "parallel")]
            if n.children.len() >= 8 && width >= 8 {
                if let Some(workers) = parallel.as_deref_mut() {
                    let values = &mut frame.child[..n.children.len() * width];
                    let responses = &mut frame.response[..n.children.len() * child_response_width];
                    self.evaluate_chance::<CERTIFYING>(
                        id,
                        p,
                        weighted,
                        values,
                        responses,
                        workers,
                        tail.len(),
                    );
                    for child in values.chunks_exact(width) {
                        accumulate(value, child);
                    }
                    if CERTIFYING {
                        for child in responses.chunks_exact(width) {
                            accumulate(response, child);
                        }
                    }
                    return;
                }
            }
            let child_value = &mut frame.child[..width];
            let child_response = &mut frame.response[..child_response_width];
            for &child in &n.children {
                let kernel = self.kernel(self.nodes[child].context);
                mask_reach(weighted, &kernel.valid[1 - p], reach);
                self.evaluate_into::<CERTIFYING>(
                    child,
                    p,
                    reach,
                    child_response,
                    child_value,
                    tail,
                    parallel.as_deref_mut(),
                );
                accumulate(value, child_value);
                accumulate(response, child_response);
            }
            return;
        }
        let actor = n.state.to_act.unwrap() as usize;
        let count = n.actions.len();
        let length = count * self.game.spec.ranges[actor].len();
        let policy = &mut frame.policy[..length];
        self.averages().policy(id, n, policy);
        // A final fold/call has no strategic continuation. Use the same
        // f64 compatible masses for both leaves on an own decision. Against
        // a frozen opponent the two leaf reaches can be priced together.
        if n.state.board.len() == 5 && count == 2 {
            let fold = &self.nodes[n.children[0]];
            let call = &self.nodes[n.children[1]];
            if fold.state.phase == Phase::Fold && call.state.phase == Phase::Showdown {
                let kernel = self.kernel(n.context);
                let fold_values = &mut frame.child[..width];
                let call_values = &mut frame.response[..width];
                let masses = &mut frame.masses[..width];
                if actor == p {
                    kernel.fold_call_into(
                        p,
                        opponent,
                        fold.payoffs[p][0],
                        call.payoffs[p],
                        fold_values,
                        call_values,
                        masses,
                    );
                    if let Some(entry) = frame
                        .action_values
                        .iter_mut()
                        .find(|entry| entry.node_id == id)
                    {
                        entry.values[0].copy_from_slice(fold_values);
                        entry.values[1].copy_from_slice(call_values);
                    }
                    for (((v, &f), &c), row) in value
                        .iter_mut()
                        .zip(&*fold_values)
                        .zip(&*call_values)
                        .zip(policy.as_chunks::<2>().0)
                    {
                        *v = (0.0 + f * row[0]) + c * row[1];
                    }
                    if CERTIFYING {
                        for ((r, &f), &c) in
                            response.iter_mut().zip(&*fold_values).zip(&*call_values)
                        {
                            *r = f.max(c);
                        }
                    }
                } else {
                    let called = &mut tail[0].other[..opponent.len()];
                    for (((f, c), &w), row) in reach
                        .iter_mut()
                        .zip(&mut *called)
                        .zip(opponent)
                        .zip(policy.as_chunks::<2>().0)
                    {
                        *f = w * row[0];
                        *c = w * row[1];
                    }
                    kernel.response_into(
                        p,
                        reach,
                        called,
                        fold.payoffs[p],
                        call.payoffs[p],
                        value,
                        fold_values,
                        masses,
                    );
                    if CERTIFYING {
                        response.copy_from_slice(value);
                    }
                }
                return;
            }
        }
        let child_value = &mut frame.child[..width];
        let child_response = &mut frame.response[..child_response_width];
        let mut capture = frame
            .action_values
            .iter_mut()
            .find(|entry| entry.node_id == id);
        if actor == p {
            response.fill(f64::NEG_INFINITY);
            for (a, &child) in n.children.iter().enumerate() {
                self.evaluate_into::<CERTIFYING>(
                    child,
                    p,
                    opponent,
                    child_response,
                    child_value,
                    tail,
                    parallel.as_deref_mut(),
                );
                if let Some(entry) = capture.as_deref_mut() {
                    entry.values[a].copy_from_slice(child_value);
                }
                for ((value, &child), probability) in value
                    .iter_mut()
                    .zip(&*child_value)
                    .zip(action_probabilities(policy, count, a))
                {
                    *value += child * probability;
                }
                for (response, &child) in response.iter_mut().zip(&*child_response) {
                    *response = response.max(child);
                }
            }
        } else {
            response.fill(0.0);
            for (a, &child) in n.children.iter().enumerate() {
                for ((next, &weight), probability) in reach
                    .iter_mut()
                    .zip(opponent)
                    .zip(action_probabilities(policy, count, a))
                {
                    *next = weight * probability;
                }
                self.evaluate_into::<CERTIFYING>(
                    child,
                    p,
                    reach,
                    child_response,
                    child_value,
                    tail,
                    parallel.as_deref_mut(),
                );
                accumulate(value, child_value);
                accumulate(response, child_response);
            }
        }
    }
    pub fn check(&mut self) -> Result<Snapshot, CoreError> {
        self.check_with_successor_budget(layout::SUCCESSOR_CAPTURE_BYTES)
    }

    #[cfg(feature = "wasm")]
    pub(crate) fn checkpoint(&mut self) -> Result<Result<Snapshot, Quality>, CoreError> {
        self.check_frozen(layout::SUCCESSOR_CAPTURE_BYTES, false)
    }

    fn check_with_successor_budget(
        &mut self,
        successor_bytes: usize,
    ) -> Result<Snapshot, CoreError> {
        self.check_frozen(successor_bytes, true)
            .map(|result| result.expect("full checks always include a strategy identity"))
    }

    fn check_frozen(
        &mut self,
        mut successor_bytes: usize,
        hash_unqualified: bool,
    ) -> Result<Result<Snapshot, Quality>, CoreError> {
        if self.iterations == 0 {
            return Err(invalid("unfinished", "no trained average policy exists"));
        }
        let mut profile = [0.0; 2];
        let mut br = [0.0; 2];
        let mut residual = 0.0f64;
        // Failed checks must never expose a cache belonging to another policy.
        self.profile_action_values.clear();
        let mut captured_values = Vec::new();
        let root = &self.nodes[0];
        let mut workers = std::mem::take(&mut self.parallel_scratch);
        for p in 0..2 {
            let prior = self.priors(p);
            let other = self.priors(1 - p);
            // Both recurrences have identical opponent reach at every leaf.
            // Share terminal kernels, but keep profile expectation and own-hand
            // information-set maximization separate, in the same sum order.
            let mut v = vec![0.0; prior.len()];
            let mut b = vec![0.0; prior.len()];
            let mut scratch = scratch::evaluation(&self.scratch, !workers.is_empty());
            if root.state.to_act == Some(p as u8) {
                scratch[0]
                    .action_values
                    .push(scratch::ProfileActionValues::new(
                        0,
                        root.actions.len(),
                        prior.len(),
                    ));
            }
            // Every node has one ordered path in this frozen game. Before any
            // public card is dealt, the child actor's pass has the same
            // opponent reach as a view replaying that one root action. A
            // chance edge would change this scale and is deliberately uncached.
            for &child_id in &root.children {
                let child = &self.nodes[child_id];
                if child.state.to_act != Some(p as u8) || child.context != root.context {
                    continue;
                }
                let count = child.actions.len();
                if let Some(remaining) = successor_bytes
                    .checked_sub(scratch::ProfileActionValues::bytes(count, prior.len()))
                {
                    successor_bytes = remaining;
                    scratch[1]
                        .action_values
                        .push(scratch::ProfileActionValues::new(
                            child_id,
                            count,
                            prior.len(),
                        ));
                }
            }
            self.evaluate_into::<true>(
                0,
                p,
                &other,
                &mut b,
                &mut v,
                &mut scratch,
                if workers.is_empty() {
                    None
                } else {
                    Some(&mut workers)
                },
            );
            profile[p] =
                v.iter().zip(&prior).map(|(v, w)| v * w).sum::<f64>() / self.game.compatible_mass;
            br[p] =
                b.iter().zip(&prior).map(|(v, w)| v * w).sum::<f64>() / self.game.compatible_mass;
            for frame in scratch.iter_mut().take(2) {
                captured_values.append(&mut frame.action_values);
            }
        }
        self.parallel_scratch = workers;
        let pot = self.game.starting_pot() as f64 / self.game.spec.units_per_bb as f64;
        let target = pot * self.options.target_pot_fraction;
        let raw_gains: [f64; 2] = std::array::from_fn(|p| br[p] - profile[p]);
        let gains = raw_gains.map(|v| v.max(0.0));
        let nash = gains.iter().sum::<f64>();
        let qualified = nash <= target;
        // Progress checks still evaluate and validate the complete policy. Only
        // a snapshot needs to stream all canonical policy bytes through SHA.
        let mut identity = (qualified || hash_unqualified).then(Sha256::new);
        let algorithm = match self.game.spec.board.len() {
            3 if self.warm_start.is_some() => WARM_ALGORITHM,
            3 if self.schedule == TrainingSchedule::WideFlopConditioned => {
                WIDE_FLOP_CONDITIONED_ALGORITHM
            }
            3 if self.schedule == TrainingSchedule::WideFlopLearned => WIDE_FLOP_LEARNED_ALGORITHM,
            3 if self.schedule == TrainingSchedule::WideFlopActive => WIDE_FLOP_ACTIVE_ALGORITHM,
            3 if self.schedule == TrainingSchedule::WideFlopCycle => WIDE_FLOP_CYCLE_ALGORITHM,
            3 if self.schedule == TrainingSchedule::WideFlopSelective => {
                WIDE_FLOP_SELECTIVE_ALGORITHM
            }
            3 if self.schedule == TrainingSchedule::WideFlopAdaptive => {
                WIDE_FLOP_ADAPTIVE_ALGORITHM
            }
            3 if self.schedule == TrainingSchedule::WideFlopPriority => {
                WIDE_FLOP_PRIORITY_ALGORITHM
            }
            3 if self.schedule == TrainingSchedule::WideFlopAccelerated => {
                WIDE_FLOP_ACCELERATED_ALGORITHM
            }
            3 if self.schedule == TrainingSchedule::WideFlopCompact => WIDE_FLOP_COMPACT_ALGORITHM,
            3 if self.schedule == TrainingSchedule::WideFlopSeeded => WIDE_FLOP_SEEDED_ALGORITHM,
            3 if self.schedule == TrainingSchedule::WideFlopExtended => {
                WIDE_FLOP_EXTENDED_ALGORITHM
            }
            3 if self.schedule == TrainingSchedule::WideFlopBatchedExtended => {
                WIDE_FLOP_BATCHED_EXTENDED_ALGORITHM
            }
            3 if self.schedule == TrainingSchedule::WideFlopBatched => WIDE_FLOP_BATCHED_ALGORITHM,
            3 if self.schedule == TrainingSchedule::WideFlopDense => WIDE_FLOP_DENSE_ALGORITHM,
            3 if self.schedule == TrainingSchedule::WideFlopRunout => WIDE_FLOP_RUNOUT_ALGORITHM,
            3 if self.schedule == TrainingSchedule::WideFlop => WIDE_FLOP_ALGORITHM,
            3 => FLOP_ALGORITHM,
            4 => TURN_ALGORITHM,
            _ => ALGORITHM,
        };
        if let Some(identity) = &mut identity {
            identity.update(self.game.key.as_bytes());
            identity.update(algorithm.as_bytes());
            if self.schedule == TrainingSchedule::WideFlopLearned {
                identity.update(Sha256::digest(initialize::learned::MODEL));
            } else if self.schedule == TrainingSchedule::WideFlopConditioned {
                identity.update(Sha256::digest(initialize::conditioned::MODEL));
            }
            identity.update(self.iterations.to_le_bytes());
            if let Some((origin, strength)) = &self.warm_start {
                identity.update(origin.as_bytes());
                identity.update(strength.to_le_bytes());
            }
        }
        let policy_capacity = self
            .scratch
            .iter()
            .map(|frame| frame.policy.len())
            .max()
            .unwrap();
        if self.schedule.is_batched() {
            let verify = if matches!(
                self.schedule,
                TrainingSchedule::WideFlopActive
                    | TrainingSchedule::WideFlopLearned
                    | TrainingSchedule::WideFlopConditioned
            ) {
                policy_hash::verify_parallel_packed
            } else {
                policy_hash::verify_parallel
            };
            residual = verify(
                &self.nodes,
                self.averages(),
                self.game.spec.ranges.each_ref().map(Vec::len),
                policy_capacity,
                self.parallel_scratch.len(),
                identity.as_mut(),
            )?;
        } else {
            let mut policy = vec![0.0; policy_capacity];
            let mut policy_bytes = vec![0u8; 8192];
            for n in self
                .nodes
                .iter()
                .filter(|n| n.state.phase == Phase::Decision)
            {
                let length =
                    n.actions.len() * self.game.spec.ranges[n.state.to_act.unwrap() as usize].len();
                let policy = &mut policy[..length];
                Self::normalize(
                    &self.average[n.offset..n.offset + length],
                    policy,
                    n.actions.len(),
                );
                for row in policy.chunks(n.actions.len()) {
                    if row.iter().any(|p| !p.is_finite() || *p < 0.0 || *p > 1.0) {
                        return Err(invalid("numerics", "invalid frozen probability"));
                    }
                    residual = residual.max((row.iter().sum::<f64>() - 1.0).abs());
                }
                if let Some(identity) = &mut identity {
                    policy_hash::append(identity, policy, &mut policy_bytes);
                }
            }
        }
        let conservation = (profile.iter().sum::<f64>() - pot).abs();
        let tolerance = 1e-9
            * (1.0
                + pot
                + self.game.spec.stacks.iter().sum::<u64>() as f64
                    / self.game.spec.units_per_bb as f64);
        if profile.iter().chain(&br).any(|v| !v.is_finite())
            || raw_gains.iter().any(|v| *v < -tolerance)
            || conservation > tolerance
            || residual > 1e-12
        {
            return Err(invalid(
                "numerics",
                "frozen-policy response or payoff consistency failed",
            ));
        }
        let quality = Quality {
            profile_value_bb: profile,
            best_response_value_bb: br,
            response_gain_bb: gains,
            nash_conv_bb: nash,
            exploitability_bb: nash / 2.0,
            starting_pot_bb: pot,
            requested_target_bb: target,
            requested_pot_fraction: self.options.target_pot_fraction,
            attained_pot_fraction: nash / pot,
            probability_residual: residual,
            conservation_residual_bb: conservation,
            qualified,
        };
        let Some(identity) = identity else {
            return Ok(Err(quality));
        };
        let snapshot = Snapshot {
            schema_version: 1,
            algorithm,
            game_key: self.game.key.clone(),
            strategy_key: format!("{:x}", identity.finalize()),
            warm_start: self.warm_start.clone(),
            iterations: self.iterations,
            nodes: self.nodes.len(),
            geometry_nodes: self.geometry_nodes,
            board_contexts: self.boards.len(),
            board_kernels: self.hands.len(),
            layout: if self.packed.is_some() {
                "shared-betting-geometry-distinct-history-i16-u16-v1"
            } else {
                "shared-betting-geometry-distinct-history-lazy-f64-v2"
            },
            combo_action_cells: self.averages().len(),
            estimated_peak_bytes: self.estimate,
            ev_basis: "incremental-from-study-root",
            quality,
        };
        if snapshot.quality.qualified {
            self.profile_action_values = captured_values;
        }
        self.snapshot = Some(snapshot.clone());
        Ok(Ok(snapshot))
    }
    pub fn snapshot(&self) -> Option<&Snapshot> {
        self.snapshot.as_ref()
    }
    /// Exact frozen rows for independent test/audit adapters, never training state.
    pub fn policy_dump(&self) -> Result<serde_json::Value, CoreError> {
        let s = self
            .snapshot
            .as_ref()
            .ok_or_else(|| invalid("unfinished", "check the frozen average first"))?;
        Ok(
            serde_json::json!({"snapshot":s,"game":self.game.spec,"nodes":self.nodes.iter().enumerate().map(|(id,n)|{
            let rows=if let Some(p)=n.state.to_act{let policy=self.average_policy(id);(0..self.game.spec.ranges[p as usize].len()).map(|h|serde_json::json!({"comboKey":self.game.spec.ranges[p as usize][h].combo_key,"probabilities":policy[h*n.actions.len()..(h+1)*n.actions.len()]})).collect::<Vec<_>>()}else{vec![]};
            serde_json::json!({"id":id,"state":self.node_state(id),"actions":n.actions,"cards":n.cards,"children":n.children,"rows":rows})
        }).collect::<Vec<_>>()}),
        )
    }
}
fn action_probabilities(
    policy: &[f64],
    actions: usize,
    action: usize,
) -> impl Iterator<Item = f64> + '_ {
    policy[action..].iter().step_by(actions).copied()
}

fn mask_reach(reach: &[f64], valid: &[bool], out: &mut [f64]) {
    for (next, (&weight, &legal)) in out.iter_mut().zip(reach.iter().zip(valid)) {
        *next = if legal { weight } else { 0.0 };
    }
}

fn accumulate(value: &mut [f64], child: &[f64]) {
    for (value, &child) in value.iter_mut().zip(child) {
        *value += child;
    }
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
use training::simd::discount_rows as discount;

#[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
fn discount(regrets: &mut [f64], average: &mut [f64], factors: Discount) {
    if factors.changes_regret() {
        for r in regrets {
            *r *= if *r >= 0.0 {
                factors.positive
            } else {
                factors.negative
            };
        }
    }
    if factors.average != 1.0 {
        for a in average {
            *a *= factors.average;
        }
    }
}
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cannot_finish_training_without_a_qualified_snapshot() {
        let data: serde_json::Value =
            serde_json::from_str(include_str!("../../../data/postflop/reference-v1.json")).unwrap();
        let mut spec: GameSpec =
            serde_json::from_value(data["fixtures"][0]["game"].clone()).unwrap();
        spec.stacks = [1_000, 1_000];
        let mut solve = RiverSolve::new(spec, SolveOptions::default()).unwrap();
        assert_eq!(solve.finish_training().unwrap_err().code, "unfinished");
        solve.step(1).unwrap();
        assert!(!solve.check().unwrap().quality.qualified);
        assert_eq!(solve.finish_training().unwrap_err().code, "unfinished");
        assert!(solve.regrets.capacity() > 0);
        solve.step(1).unwrap();
    }

    #[test]
    fn finished_dense_and_packed_sessions_still_serve_exact_frozen_policies() {
        let verify = || {
            let data: serde_json::Value =
                serde_json::from_str(include_str!("../../../data/postflop/reference-v1.json"))
                    .unwrap();
            let mut spec: GameSpec =
                serde_json::from_value(data["fixtures"][0]["game"].clone()).unwrap();
            spec.board.truncate(3);
            spec.acted = [true, true];
            spec.last_full_raise = 45_000;
            spec.street_bets = [0, 45_000];
            spec.stacks[1] = 0;
            spec.ranges = std::array::from_fn(|p| {
                let start = 24 + 8 * p as u8;
                (start..start + 8)
                    .map(|card| crate::game::ComboWeight {
                        combo_key: crate::cards::Combo::new(card, 40 + p as u8).key() as u16,
                        weight: f64::from(card - start + 1),
                    })
                    .collect()
            });
            for schedule in [
                TrainingSchedule::WideFlopSeeded,
                TrainingSchedule::WideFlopAdaptive,
            ] {
                let mut solve = RiverSolve::with_schedule(
                    spec.clone(),
                    SolveOptions {
                        target_pot_fraction: 0.02,
                        ..SolveOptions::default()
                    },
                    schedule,
                )
                .unwrap();
                assert!(solve.training_runouts.is_some());
                let snapshot = (0..8)
                    .find_map(|_| {
                        solve.step(16).unwrap();
                        let snapshot = solve.check().unwrap();
                        snapshot.quality.qualified.then_some(snapshot)
                    })
                    .expect("short all-in fixture must qualify");
                let key = &snapshot.strategy_key;
                let call = &solve.nodes[solve.nodes[0].children[1]];
                let turn = &solve.nodes[call.children[0]];
                let path = vec![
                    "call".to_owned(),
                    format!("card:{}", call.cards[0]),
                    format!("card:{}", turn.cards[0]),
                ];
                let snapshot = serde_json::to_value(&snapshot).unwrap();
                let root = serde_json::to_value(solve.view(key, &[]).unwrap()).unwrap();
                let leaf = serde_json::to_value(solve.view(key, &path).unwrap()).unwrap();
                let policy = solve.policy_dump().unwrap();

                solve.finish_training().unwrap();
                solve.finish_training().unwrap();
                assert_eq!(solve.regrets.capacity(), 0);
                assert!(solve.training_runouts.is_none());
                for lane in &solve.parallel_scratch {
                    assert_eq!(lane.frames.capacity(), 0);
                    assert_eq!(lane.own.capacity(), 0);
                    assert!(!lane.evaluation.is_empty());
                }
                assert_eq!(solve.step(1).unwrap_err().code, "training-finished");
                assert_eq!(
                    serde_json::to_value(solve.check().unwrap()).unwrap(),
                    snapshot
                );
                assert_eq!(
                    serde_json::to_value(solve.view(key, &[]).unwrap()).unwrap(),
                    root
                );
                assert_eq!(
                    serde_json::to_value(solve.view(key, &path).unwrap()).unwrap(),
                    leaf
                );
                assert_eq!(solve.policy_dump().unwrap(), policy);
            }
        };
        #[cfg(all(feature = "parallel", not(target_arch = "wasm32")))]
        rayon::ThreadPoolBuilder::new()
            .num_threads(3)
            .build()
            .unwrap()
            .install(verify);
        #[cfg(not(all(feature = "parallel", not(target_arch = "wasm32"))))]
        verify();
    }

    #[cfg(feature = "wasm")]
    #[test]
    fn checkpoint_reports_exact_quality_and_only_freezes_qualified_strategies() {
        let data: serde_json::Value =
            serde_json::from_str(include_str!("../../../data/postflop/reference-v1.json")).unwrap();
        let mut spec: GameSpec =
            serde_json::from_value(data["fixtures"][0]["game"].clone()).unwrap();
        spec.stacks = [1_000, 1_000];
        let mut solve = RiverSolve::new(spec, SolveOptions::default()).unwrap();
        solve.step(1).unwrap();
        let progress = solve.checkpoint().unwrap().unwrap_err();
        assert!(!progress.qualified);
        assert!(solve.snapshot().is_none());
        let full = solve.check().unwrap();
        assert_eq!(
            serde_json::to_string(&progress).unwrap(),
            serde_json::to_string(&full.quality).unwrap()
        );

        let snapshot = (0..8)
            .find_map(|_| {
                solve.step(64).unwrap();
                solve.checkpoint().unwrap().ok()
            })
            .expect("short river fixture must qualify");
        let view = solve.view(&snapshot.strategy_key, &[]).unwrap();
        let full = solve.check().unwrap();
        assert_eq!(
            serde_json::to_string(&snapshot).unwrap(),
            serde_json::to_string(&full).unwrap()
        );
        assert_eq!(
            serde_json::to_string(&view).unwrap(),
            serde_json::to_string(&solve.view(&full.strategy_key, &[]).unwrap()).unwrap()
        );
    }

    #[test]
    fn qualification_reuses_exact_root_profile_values_and_invalidates_them_on_training() {
        let data: serde_json::Value =
            serde_json::from_str(include_str!("../../../data/postflop/reference-v1.json")).unwrap();
        let original: GameSpec =
            serde_json::from_value(data["fixtures"][0]["game"].clone()).unwrap();
        for street in [4, 5] {
            for actor in [0, 1] {
                let mut spec = original.clone();
                spec.board.truncate(street);
                spec.stacks = [1000, 1000];
                spec.to_act = actor;
                spec.acted = [actor == 1, false];
                let mut solve = RiverSolve::new(
                    spec,
                    SolveOptions {
                        target_pot_fraction: 0.02,
                        ..SolveOptions::default()
                    },
                )
                .unwrap();
                assert!(solve.profile_action_values.is_empty());
                let snapshot = (0..32)
                    .find_map(|_| {
                        solve.step(64).unwrap();
                        let snapshot = solve.check().unwrap();
                        snapshot.quality.qualified.then_some(snapshot)
                    })
                    .expect("small root fixture must qualify");
                let root = &solve.nodes[0];
                let cached = &solve
                    .profile_action_values
                    .iter()
                    .find(|entry| entry.node_id == 0)
                    .unwrap()
                    .values;
                assert_eq!(cached.len(), root.actions.len());
                for (values, &child) in cached.iter().zip(&root.children) {
                    let original =
                        solve.evaluate(child, actor as usize, &solve.priors(1 - actor as usize));
                    assert_eq!(
                        values.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                        original.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
                    );
                }
                let cached_view =
                    serde_json::to_value(solve.view(&snapshot.strategy_key, &[]).unwrap()).unwrap();
                solve.profile_action_values.clear();
                let uncached_view =
                    serde_json::to_value(solve.view(&snapshot.strategy_key, &[]).unwrap()).unwrap();
                assert_eq!(cached_view, uncached_view);
                let checked = solve.check().unwrap();
                assert_eq!(checked.strategy_key, snapshot.strategy_key);
                assert!(!solve.profile_action_values.is_empty());
                solve.step(1).unwrap();
                assert!(solve.profile_action_values.is_empty());
                assert!(solve.view(&snapshot.strategy_key, &[]).is_err());
            }
        }
    }

    fn successor_view_fixture() -> GameSpec {
        let data: serde_json::Value =
            serde_json::from_str(include_str!("../../../data/postflop/reference-v1.json")).unwrap();
        let mut spec: GameSpec =
            serde_json::from_value(data["fixtures"][0]["game"].clone()).unwrap();
        spec.board.truncate(4);
        spec.stacks = [4_500, 4_500];
        spec.betting.max_raises = Some(1);
        for street in &mut spec.betting.streets[1..] {
            street.bets = std::array::from_fn(|_| vec![crate::rules::Size::To { chips: 1_000 }]);
            street.raises = std::array::from_fn(|_| vec![crate::rules::Size::To { chips: 2_500 }]);
        }
        spec.ranges = std::array::from_fn(|p| {
            (25 + p as u8..=38 + p as u8)
                .map(|high| crate::game::ComboWeight {
                    combo_key: crate::cards::Combo::new(high, high - 1).key() as u16,
                    weight: (high - 23) as f64 / 16.0,
                })
                .collect()
        });
        spec
    }

    #[test]
    fn paired_river_evaluation_matches_independent_terminal_walks() {
        for width in [8, 128, 256] {
            let mut spec = successor_view_fixture();
            spec.board.push(20);
            for (seat, range) in spec.ranges.iter_mut().enumerate() {
                *range = (0..width + seat)
                    .map(|i| crate::game::ComboWeight {
                        combo_key: ((i * 37 + seat * 13) % 1326) as u16,
                        weight: 1.0,
                    })
                    .collect();
            }
            let mut solve = RiverSolve::new(spec, SolveOptions::default()).unwrap();
            solve.step(8).unwrap();
            let mut seen = [false; 2];
            for (id, n) in solve.nodes.iter().enumerate() {
                let &[fold, call] = n.children.as_slice() else {
                    continue;
                };
                if solve.nodes[fold].state.phase != Phase::Fold
                    || solve.nodes[call].state.phase != Phase::Showdown
                {
                    continue;
                }
                let actor = n.state.to_act.unwrap() as usize;
                seen[actor] = true;
                let policy = solve.average_policy(id);
                for p in 0..2 {
                    let rows = solve.game.spec.ranges[p].len();
                    let other = solve.game.spec.ranges[1 - p].len();
                    let mut frames = scratch::evaluation(&solve.scratch[n.depth..], false);
                    if p == actor {
                        frames[0]
                            .action_values
                            .push(scratch::ProfileActionValues::new(id, 2, rows));
                    }
                    for live in [other, 1, 0] {
                        let reach = (0..other)
                            .map(|i| if i < live { 1.0 / (i + 1) as f64 } else { 0.0 })
                            .collect::<Vec<_>>();
                        let mut value = vec![f64::NAN; rows];
                        let mut best = value.clone();
                        solve.evaluate_into::<true>(
                            id,
                            p,
                            &reach,
                            &mut best,
                            &mut value,
                            &mut frames,
                            None,
                        );
                        assert_eq!(value, solve.evaluate(id, p, &reach));
                        let mut profile = vec![0.0; rows];
                        let mut response = vec![f64::NEG_INFINITY; rows];
                        for (a, &child) in n.children.iter().enumerate() {
                            if p == actor {
                                let leaf = solve.evaluate(child, p, &reach);
                                if live > 0 {
                                    assert_eq!(frames[0].action_values[0].values[a], leaf);
                                }
                                for i in 0..rows {
                                    profile[i] += leaf[i] * policy[2 * i + a];
                                    response[i] = response[i].max(leaf[i]);
                                }
                            } else {
                                let split = reach
                                    .iter()
                                    .enumerate()
                                    .map(|(i, w)| w * policy[2 * i + a])
                                    .collect::<Vec<_>>();
                                accumulate(&mut profile, &solve.evaluate(child, p, &split));
                                response.copy_from_slice(&profile);
                            }
                        }
                        assert_eq!(value, profile);
                        assert_eq!(best, response);
                    }
                }
            }
            assert_eq!(seen, [true, true]);
        }
    }

    fn successor_view_audit() -> Vec<String> {
        let mut solve = RiverSolve::new(
            successor_view_fixture(),
            SolveOptions {
                target_pot_fraction: 0.02,
                ..SolveOptions::default()
            },
        )
        .unwrap();
        let snapshot = (0..8)
            .find_map(|_| {
                solve.step(64).unwrap();
                let checked = solve.check().unwrap();
                checked.quality.qualified.then_some(checked)
            })
            .expect("weighted turn fixture must qualify");
        let view =
            |solve: &RiverSolve, path: &[String]| solve.view(&snapshot.strategy_key, path).unwrap();
        let path = |ids: &[&str]| ids.iter().map(|id| (*id).to_owned()).collect::<Vec<_>>();
        let chance_path = path(&["check", "check"]);
        let chance = view(&solve, &chance_path);
        let river_paths: Vec<_> = [24, 25]
            .iter()
            .map(|card| {
                assert!(chance.chance_cards.iter().any(|entry| entry.card == *card));
                let mut path = chance_path.clone();
                path.push(format!("card:{card}"));
                path
            })
            .collect();
        let mut paths = vec![
            vec![],
            path(&["check"]),
            path(&["wager:1000"]),
            path(&["wager:4500"]),
            path(&["wager:1000", "wager:2500"]),
            path(&["wager:1000", "fold"]),
            chance_path,
        ];
        paths.extend(river_paths);
        let cached_ids: Vec<_> = solve
            .profile_action_values
            .iter()
            .map(|e| e.node_id)
            .collect();
        for path in &paths[..4] {
            assert!(cached_ids.contains(&view(&solve, path).node_id));
        }
        for path in &paths[4..] {
            assert!(!cached_ids.contains(&view(&solve, path).node_id));
        }
        assert_ne!(
            view(&solve, &paths[7]).rows.len(),
            view(&solve, &paths[8]).rows.len()
        );
        let render = |engine: &RiverSolve| {
            paths
                .iter()
                .map(|path| serde_json::to_string(&view(engine, path)).unwrap())
                .collect::<Vec<_>>()
        };
        let cached = render(&solve);
        let first = view(&solve, &paths[1]);
        let budget = scratch::ProfileActionValues::bytes(first.actions.len(), first.rows.len());
        let expected_snapshot = serde_json::to_string(&snapshot).unwrap();
        for (budget, cache_size) in [(budget, 2), (0, 1)] {
            let checked = solve.check_with_successor_budget(budget).unwrap();
            assert_eq!(solve.profile_action_values.len(), cache_size);
            assert_eq!(serde_json::to_string(&checked).unwrap(), expected_snapshot);
            assert_eq!(render(&solve), cached);
        }
        let mut audited = vec![expected_snapshot];
        audited.extend(cached);
        audited
    }

    #[test]
    fn successor_profile_values_match_uncached_views_with_blockers_and_a_byte_limit() {
        successor_view_audit();
    }

    #[cfg(feature = "parallel")]
    #[test]
    fn successor_profile_values_match_across_serial_four_and_eight_chance_lanes() {
        let audit = |threads| {
            rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap()
                .install(successor_view_audit)
        };
        let serial = audit(1);
        for threads in [3, 7] {
            let mut actual = audit(threads);
            let mut expected: serde_json::Value = serde_json::from_str(&serial[0]).unwrap();
            let projected: serde_json::Value = serde_json::from_str(&actual[0]).unwrap();
            assert!(
                projected["estimatedPeakBytes"].as_u64() > expected["estimatedPeakBytes"].as_u64()
            );
            expected["estimatedPeakBytes"] = projected["estimatedPeakBytes"].clone();
            assert_eq!(projected, expected);
            assert_eq!(actual.split_off(1), serial[1..]);
        }
    }

    #[test]
    fn successor_profile_values_keep_zero_reach_counterfactuals_unavailable() {
        let data: serde_json::Value =
            serde_json::from_str(include_str!("../../../data/postflop/reference-v1.json")).unwrap();
        let mut spec: GameSpec =
            serde_json::from_value(data["fixtures"][0]["game"].clone()).unwrap();
        spec.stacks = [1_000, 1_000];
        let mut solve = RiverSolve::new(spec, SolveOptions::default()).unwrap();
        solve.step(1).unwrap();
        // On this board OOP's lone hand wins at showdown. Its pure all-in
        // and IP's fold are an equilibrium if OOP also calls after check/bet.
        solve.average.fill(0.0);
        for (id, n) in solve.nodes.iter().enumerate() {
            let Some(actor) = n.state.to_act else {
                continue;
            };
            let kind = match (id, actor, n.state.street_bets) {
                (0, ..) => "bet",
                (_, 0, _) => "call",
                (_, _, [0, 0]) => "check",
                _ => "fold",
            };
            let a = n
                .actions
                .iter()
                .position(|action| action.kind == kind)
                .unwrap();
            solve.average[n.offset + a] = 1.0;
        }
        let snapshot = solve.check().unwrap();
        assert!(snapshot.quality.qualified);
        let path = ["check".to_owned()];
        let cached = solve.view(&snapshot.strategy_key, &path).unwrap();
        assert!(solve
            .profile_action_values
            .iter()
            .any(|entry| entry.node_id == cached.node_id));
        assert!(cached.zero_reach);
        assert!(!cached.rows.is_empty());
        assert!(cached.rows.iter().all(|row| row.posterior_weight == 0.0
            && row.action_ev_bb.iter().all(Option::is_none)
            && row.policy_ev_bb.is_none()));
        solve.profile_action_values.clear();
        let uncached = solve.view(&snapshot.strategy_key, &path).unwrap();
        assert_eq!(
            serde_json::to_string(&cached).unwrap(),
            serde_json::to_string(&uncached).unwrap()
        );
    }
    #[test]
    fn interactive_tolerance_does_not_change_the_frozen_policy_or_core_default() {
        assert_eq!(SolveOptions::default().target_pot_fraction, 0.005);
        let data: serde_json::Value =
            serde_json::from_str(include_str!("../../../data/postflop/reference-v1.json")).unwrap();
        let spec: GameSpec = serde_json::from_value(data["fixtures"][0]["game"].clone()).unwrap();
        let mut keys = Vec::new();
        let mut metrics = Vec::new();
        for target in [0.005, 0.01, 0.02] {
            let mut solve = RiverSolve::new(
                spec.clone(),
                SolveOptions {
                    target_pot_fraction: target,
                    ..SolveOptions::default()
                },
            )
            .unwrap();
            solve.step(8).unwrap();
            let snapshot = solve.check().unwrap();
            assert_eq!(snapshot.quality.requested_pot_fraction, target);
            assert_eq!(
                snapshot.quality.qualified,
                snapshot.quality.nash_conv_bb <= snapshot.quality.starting_pot_bb * target
            );
            keys.push(snapshot.strategy_key);
            metrics.push(snapshot.quality.nash_conv_bb);
        }
        assert!(keys.windows(2).all(|w| w[0] == w[1]));
        assert!(metrics.windows(2).all(|w| w[0] == w[1]));
        for target in [0.0, -0.01, 0.020001, f64::NAN, f64::INFINITY] {
            assert!(RiverSolve::new(
                spec.clone(),
                SolveOptions {
                    target_pot_fraction: target,
                    ..SolveOptions::default()
                }
            )
            .is_err());
        }
    }
    #[test]
    #[cfg(feature = "parallel")]
    fn chance_lanes_preserve_exact_policies_values_and_average_recall() {
        let data: serde_json::Value =
            serde_json::from_str(include_str!("../../../data/postflop/reference-v1.json")).unwrap();
        let mut spec: GameSpec =
            serde_json::from_value(data["fixtures"][0]["game"].clone()).unwrap();
        spec.board.truncate(4);
        spec.stacks = [1000, 1000];
        for seat in &mut spec.ranges {
            *seat = (25..=50)
                .map(|high| crate::game::ComboWeight {
                    combo_key: high * (high - 1) / 2 + high - 1,
                    weight: 1.0,
                })
                .collect();
        }
        let mut baseline = None;
        for threads in [1, 3, 7, 9] {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap();
            let value = pool.install(|| {
                let mut solve = RiverSolve::new(spec.clone(), SolveOptions::default()).unwrap();
                solve.step(8).unwrap();
                let snapshot = solve.check().unwrap();
                serde_json::json!({"key":snapshot.strategy_key,"quality":snapshot.quality})
            });
            if let Some(ref expected) = baseline {
                assert_eq!(&value, expected);
            } else {
                baseline = Some(value);
            }
        }
    }
    #[test]
    fn lazy_policy_views_use_the_subtrees_actual_depth() {
        let data: serde_json::Value =
            serde_json::from_str(include_str!("../../../data/postflop/reference-v1.json")).unwrap();
        let mut spec: GameSpec =
            serde_json::from_value(data["fixtures"][0]["game"].clone()).unwrap();
        spec.betting.max_raises = Some(1);
        spec.betting.include_all_in = false;
        spec.betting.streets[2].bets = [
            vec![crate::rules::Size::Pot { basis_points: 3300 }],
            vec![
                crate::rules::Size::Pot { basis_points: 2500 },
                crate::rules::Size::Pot { basis_points: 7500 },
            ],
        ];
        let mut solve = RiverSolve::new(spec, SolveOptions::default()).unwrap();
        let mut snapshot = None;
        for _ in 0..64 {
            solve.step(64).unwrap();
            let checked = solve.check().unwrap();
            if checked.quality.qualified {
                snapshot = Some(checked);
                break;
            }
        }
        let snapshot = snapshot.expect("bounded asymmetric river fixture must qualify");
        assert!(solve.view(&snapshot.strategy_key, &[]).is_ok());
    }
    #[test]
    fn dcfr_discounts_both_signs_and_average() {
        let mut r = [4.0, -4.0];
        let mut a = [2.0, 6.0];
        super::discount(
            &mut r,
            &mut a,
            Discount {
                positive: 0.75,
                negative: 0.5,
                average: 0.25,
            },
        );
        assert_eq!(r, [3.0, -2.0]);
        assert_eq!(a, [0.5, 1.5]);
    }
    #[test]
    fn final_walk_matches_a_separate_full_discount_including_skipped_rows() {
        let data: serde_json::Value =
            serde_json::from_str(include_str!("../../../data/postflop/reference-v1.json")).unwrap();
        let mut game: GameSpec =
            serde_json::from_value(data["fixtures"][0]["game"].clone()).unwrap();
        game.board.truncate(4);
        game.stacks = [2000, 2000];
        let run = |fused: bool, zero: bool, negative: f64| {
            let mut s = RiverSolve::new(game.clone(), SolveOptions::default()).unwrap();
            s.step(5).unwrap();
            let mut own = vec![1.0; s.game.spec.ranges[1].len()];
            let mut opponent = s.priors(0);
            if zero {
                own.fill(0.0);
                opponent.fill(0.0);
            }
            let mut values = vec![0.0; own.len()];
            let mut scratch = std::mem::take(&mut s.scratch);
            let factors = Discount {
                positive: 0.83,
                negative,
                average: 0.79,
            };
            s.train(
                0,
                1,
                &own,
                &opponent,
                &mut values,
                &mut scratch,
                fused.then_some(factors),
                None,
            );
            if !fused {
                for n in &s.nodes {
                    let Some(actor) = n.state.to_act else {
                        continue;
                    };
                    let end = n.offset + n.actions.len() * s.game.spec.ranges[actor as usize].len();
                    let response = n.actions.iter().any(|a| a.kind == "call");
                    super::discount(
                        &mut s.regrets[n.offset..end],
                        &mut s.average[n.offset..end],
                        Discount {
                            negative: if response { negative } else { 0.5 },
                            ..factors
                        },
                    );
                }
            }
            values
                .into_iter()
                .chain(s.regrets)
                .chain(s.average)
                .map(f64::to_bits)
                .collect::<Vec<_>>()
        };
        for zero in [true, false] {
            for negative in [0.5, 0.9] {
                assert!(run(true, zero, negative) == run(false, zero, negative));
            }
        }
    }

    #[test]
    fn zero_reach_skip_requires_both_regret_and_averaging_contributions_to_vanish() {
        let fixtures: serde_json::Value =
            serde_json::from_str(include_str!("../../../data/postflop/reference-v1.json")).unwrap();
        let game: GameSpec =
            serde_json::from_value(fixtures["fixtures"][0]["game"].clone()).unwrap();
        for (own_zero, other_zero) in [(true, true), (true, false), (false, true)] {
            let mut solve = RiverSolve::new(game.clone(), SolveOptions::default()).unwrap();
            let own = vec![if own_zero { 0.0 } else { 1.0 }; solve.game.spec.ranges[0].len()];
            let other = if other_zero {
                vec![0.0; solve.game.spec.ranges[1].len()]
            } else {
                solve.priors(1)
            };
            let mut value = vec![f64::NAN; own.len()];
            let mut scratch = std::mem::take(&mut solve.scratch);
            solve.train(0, 0, &own, &other, &mut value, &mut scratch, None, None);
            assert!(value.iter().all(|v| v.is_finite()));
            assert_eq!(solve.average.iter().any(|v| *v != 0.0), !own_zero);
            assert_eq!(solve.regrets.iter().any(|v| *v != 0.0), !other_zero);
            if other_zero {
                assert!(value.iter().all(|v| *v == 0.0));
            }
        }
    }
}
