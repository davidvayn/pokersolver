//! Batched river updates read regret policy directly from packed rows.
//! Only the owning player's updated rows need staging, one decision at a time.
use super::{scratch, Discount, Node, Staging, Tables, Walk};
use crate::river::{
    compact::fast::{pack_average_with_max, pack_regret_with_max},
    kernel::{self, RiverBatch},
};

mod jam;
mod raised;

const REGRET_CODES: f64 = i16::MAX as f64;
const AVERAGE_CODES_SQUARED: f64 = (u16::MAX as f64) * (u16::MAX as f64);

// Always record the initial profile. While early policies are changing
// rapidly, rotate the direct river subtrees in three groups. All seats
// and actions at one river use the same sampling weight. Node IDs and
// absolute iteration counts are independent of lane order and batching.
fn average_weight(iteration: Option<u32>, id: usize) -> f64 {
    match iteration {
        Some(t @ 2..=43) => {
            if (id % 3 + t as usize).is_multiple_of(3) {
                3.0
            } else {
                0.0
            }
        }
        _ => 1.0,
    }
}

impl Walk<'_> {
    pub(super) fn river_direct(
        &self,
        id: usize,
        own: &[f64],
        opponent: &[f64],
        value: &mut [f64],
        tables: &mut Tables,
        stage: &mut Staging,
        scratch: &mut [scratch::Frame],
    ) -> bool {
        let root = &self.nodes[id];
        if !root.river_block {
            return self.turn_cycle
                && self.river_direct_raised(id, own, opponent, value, tables, stage, scratch);
        }
        if root.children.len() != 3 {
            return self.turn_cycle
                && self.river_direct_jam(id, own, opponent, value, tables, stage, scratch);
        }
        let checked = &self.nodes[root.children[0]];
        let kernel = self.kernel(root);
        if checked.children.len() != 3
            || !kernel.supports_batched_river(self.p, kernel::MAX_FULL_BATCH_HANDS)
        {
            return false;
        }

        let p = self.p;
        let root_is_ours = root.state.to_act == Some(p as u8);
        let (our_id, other) = if root_is_ours {
            (id, checked)
        } else {
            (root.children[0], root)
        };
        let ours = &self.nodes[our_id];
        let responses = [other.children[1], other.children[2]];
        let wagers = [ours.children[1], ours.children[2]].map(|id| &self.nodes[id]);
        let check = &self.nodes[checked.children[0]];
        let [frame, reaches, left, right, ..] = scratch else {
            unreachable!("river block scratch depth")
        };
        let width = own.len();
        let opposing_width = opponent.len();
        let [check_reach, bet_reach, shove_reach] = [
            &mut reaches.own[..opposing_width],
            &mut reaches.other[..opposing_width],
            &mut reaches.masses[..opposing_width],
        ];
        let offset = other.offset - tables.base;
        action_reaches::<3, false>(
            &tables.regrets[offset..offset + 3 * opposing_width],
            opponent,
            [&mut *check_reach, &mut *bet_reach, &mut *shove_reach],
        );
        let parent_reach = if root_is_ours {
            opponent
        } else {
            &*check_reach
        };
        for (node, reach) in wagers.into_iter().zip([&mut *left, &mut *right]) {
            let offset = node.offset - tables.base;
            action_reaches::<2, false>(
                &tables.regrets[offset..offset + 2 * opposing_width],
                parent_reach,
                [
                    &mut reach.own[..opposing_width],
                    &mut reach.other[..opposing_width],
                    &mut [],
                ],
            );
        }

        let terminal = |node: &Node, action: usize| self.nodes[node.children[action]].payoffs[p];
        let [bet_call, shove_call] = responses.map(|node| terminal(&self.nodes[node], 1));
        let [wager_call, all_in_call] = wagers.map(|node| terminal(node, 1));
        let [wager_fold, all_in_fold] = wagers.map(|node| terminal(node, 0)[0]);
        let (check_value, wager_values) = frame.children[..3 * width].split_at_mut(width);
        let (wager_value, all_in_value) = wager_values.split_at_mut(width);
        let bet_call_value = &mut left.children[..width];
        let shove_call_value = &mut right.children[..width];
        let bet_mass = &mut left.masses[..width];
        let shove_mass = &mut right.masses[..width];
        kernel.batched_river_streamed_into(RiverBatch {
            player: p,
            reaches: [
                bet_reach,
                shove_reach,
                &left.other[..opposing_width],
                &right.other[..opposing_width],
            ],
            fold_reaches: [&left.own[..opposing_width], &right.own[..opposing_width]],
            showdown: [bet_call, shove_call, wager_call, all_in_call],
            fold_pay: [wager_fold, all_in_fold],
            check_reach,
            check_showdown: check.payoffs[p],
            check_value: &mut *check_value,
            check_mass: &mut frame.masses[..width],
            root_is_ours,
            values: [
                &mut *bet_call_value,
                &mut *shove_call_value,
                &mut *wager_value,
                &mut *all_in_value,
            ],
            response_mass: [&mut *bet_mass, &mut *shove_mass],
        });

        // Rescale exceptionally small average masses before entering f32. A
        // common scale suffices since a check reach is at most its parent reach.
        let stored = [our_id, responses[0], responses[1]]
            .into_iter()
            .map(|id| tables.scales[id - tables.first][1])
            .fold(0.0, f64::max);
        let weight = average_weight(self.selective_iteration, id);
        let reference = if weight != 0.0 && stored < 1e-24 {
            own.iter()
                .copied()
                .fold(stored, f64::max)
                .max(f64::MIN_POSITIVE)
        } else {
            1.0
        };

        // Sample a rotating set of private rows to rank the next turn jobs.
        // The five payoffs are already available. No extra showdown pass or
        // change to any training probability is needed.
        #[cfg(feature = "parallel")]
        let br = &mut reaches.children[..width];
        #[cfg(feature = "parallel")]
        if let Some(first) = tables.sample {
            let fold1 = terminal(&self.nodes[responses[0]], 0)[0];
            let fold2 = terminal(&self.nodes[responses[1]], 0)[0];
            for i in (first..width).step_by(16) {
                let r = (fold1 * bet_mass[i]).max(bet_call_value[i])
                    + (fold2 * shove_mass[i]).max(shove_call_value[i]);
                let a = wager_value[i].max(all_in_value[i]);
                br[i] = if root_is_ours {
                    (r + check_value[i]).max(a)
                } else {
                    r + check_value[i].max(a)
                };
            }
        }
        let response_data = [
            (responses[0], &bet_mass[..], &bet_call_value[..]),
            (responses[1], &shove_mass[..], &shove_call_value[..]),
        ];
        if root_is_ours {
            let offset = ours.offset - tables.base;
            let check_own = &mut frame.own[..width];
            if weight != 0.0 {
                action_reaches::<3, true>(
                    &tables.regrets[offset..offset + 3 * width],
                    own,
                    [check_own, &mut [], &mut []],
                );
            }
            for (id, mass, call) in response_data {
                let node = &self.nodes[id];
                update_decision::<2, true>(
                    id,
                    node,
                    if weight != 0.0 { check_own } else { own },
                    [mass, call, mass],
                    terminal(node, 0)[0],
                    check_value,
                    self.discount,
                    false,
                    weight,
                    reference,
                    tables,
                    stage,
                );
            }
        }
        update_decision::<3, false>(
            our_id,
            ours,
            own,
            [check_value, wager_value, all_in_value],
            1.0,
            value,
            self.discount.at(ours),
            self.adaptive,
            weight,
            reference,
            tables,
            stage,
        );
        if !root_is_ours {
            for (id, mass, call) in response_data {
                let node = &self.nodes[id];
                update_decision::<2, true>(
                    id,
                    node,
                    own,
                    [mass, call, mass],
                    terminal(node, 0)[0],
                    value,
                    self.discount,
                    false,
                    weight,
                    reference,
                    tables,
                    stage,
                );
            }
        }
        #[cfg(feature = "parallel")]
        if let Some(first) = tables.sample {
            for i in (first..width).step_by(16) {
                tables.gain +=
                    (br[i] - value[i]).max(0.0) * own[i] * self.game.spec.ranges[p][i].weight;
            }
        }
        true
    }
}

#[inline]
fn scalar_policy<const ACTIONS: usize>(codes: &[i16]) -> [f32; ACTIONS] {
    normalized(std::array::from_fn(|a| codes[a].max(0) as f32))
}

#[inline]
fn normalized<const ACTIONS: usize>(positive: [f32; ACTIONS]) -> [f32; ACTIONS] {
    let sum = if ACTIONS == 2 {
        positive[0] + positive[1]
    } else {
        (positive[0] + positive[1]) + positive[2]
    };
    // Tiny unpacked increments can have a non-finite reciprocal. Treat
    // subnormal totals as empty in both the scalar and SIMD versions.
    if sum >= f32::MIN_POSITIVE {
        let factor = 1.0 / sum;
        positive.map(|x| if x == sum { 1.0 } else { x * factor })
    } else {
        [1.0 / ACTIONS as f32; ACTIONS]
    }
}

fn action_reaches<const ACTIONS: usize, const CHECK_ONLY: bool>(
    codes: &[i16],
    reach: &[f64],
    mut out: [&mut [f64]; 3],
) {
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    let done = simd::action_reaches::<ACTIONS, CHECK_ONLY>(codes, reach, &mut out);
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    let done = 0;
    for (i, &weight) in reach.iter().enumerate().skip(done) {
        let policy = scalar_policy::<ACTIONS>(&codes[i * ACTIONS..]);
        let limit = if CHECK_ONLY { 1 } else { ACTIONS };
        for (dst, sigma) in out[..limit].iter_mut().zip(policy) {
            dst[i] = weight * f64::from(sigma);
        }
    }
}

#[derive(Clone, Copy)]
struct Factors {
    regret_unit: f32,
    average_unit: f32,
    average_reach: f64,
    previous_average: bool,
    positive: f32,
    negative: f32,
    fold: f32,
    weights: [f32; 3],
    immediate: bool,
}

#[inline]
fn average_to_f32(value: f64) -> f32 {
    if value > 0.0 {
        (value as f32).max(f32::MIN_POSITIVE)
    } else {
        0.0
    }
}

fn update_decision<const ACTIONS: usize, const RESPONSE: bool>(
    id: usize,
    node: &Node,
    own: &[f64],
    children: [&[f64]; 3],
    fold: f64,
    value: &mut [f64],
    discount: Discount,
    immediate: bool,
    weight: f64,
    reference: f64,
    tables: &mut Tables,
    stage: &mut Staging,
) {
    let record = weight != 0.0;
    let cells = own.len() * ACTIONS;
    let offset = node.offset - tables.base;
    let regrets = &mut tables.regrets[offset..offset + cells];
    let average = &mut tables.average[offset..offset + cells];
    let scale = &mut tables.scales[id - tables.first];
    let factors = Factors {
        immediate,
        regret_unit: (scale[0] / REGRET_CODES) as f32,
        average_unit: ((scale[1] / reference) * (discount.average / AVERAGE_CODES_SQUARED)) as f32,
        average_reach: weight * discount.average / reference,
        previous_average: scale[1] > 0.0 && discount.average > 0.0,
        positive: discount.positive as f32,
        negative: discount.negative as f32,
        fold: fold as f32,
        weights: std::array::from_fn(|a| node.regret_weights.get(a).copied().unwrap_or(0.0) as f32),
    };
    let next_regret = staging_f32(&mut stage.regrets, cells);
    let next_average = staging_f32(&mut stage.average, cells);
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    let kernel = if record {
        simd::update::<ACTIONS, RESPONSE, true>
    } else {
        simd::update::<ACTIONS, RESPONSE, false>
    };
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    let (done, mut regret_max, mut average_max) = kernel(
        regrets,
        average,
        own,
        children,
        value,
        factors,
        next_regret,
        next_average,
    );
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    let (done, mut regret_max, mut average_max) = (0, 0.0_f32, 0.0_f32);
    for i in done..own.len() {
        let offset = i * ACTIONS;
        let [first, second, third] = children.map(|child| child[i] as f32);
        let child = [first * factors.fold, second, third];
        let policy = scalar_policy::<ACTIONS>(&regrets[offset..]);
        let expected = if ACTIONS == 2 {
            child[0] * policy[0] + child[1] * policy[1]
        } else {
            (child[0] * policy[0] + child[1] * policy[1]) + child[2] * policy[2]
        };
        let reach = average_to_f32(own[i] * factors.average_reach);
        for a in 0..ACTIONS {
            let cell = offset + a;
            let old = f32::from(regrets[cell]) * factors.regret_unit;
            let changed = old + ((child[a] - expected) * factors.weights[a]);
            let regret = changed
                * if changed >= 0.0 {
                    factors.positive
                } else {
                    factors.negative
                };
            next_regret[cell] = regret;
            regret_max = regret_max.max(regret.abs());
            if !record {
                continue;
            }
            let code = f32::from(average[cell]);
            let mass = (code * code) * factors.average_unit + reach * policy[a];
            let supports =
                (reach > 0.0 && policy[a] > 0.0) || (factors.previous_average && code > 0.0);
            let mass = if supports {
                mass.max(f32::MIN_POSITIVE)
            } else {
                mass
            };
            next_average[cell] = mass;
            average_max = average_max.max(mass);
        }
        // Opening decisions can pass the new continuation value to earlier
        // streets immediately. The regret baseline, own reach and average
        // above all use the pre-update policy. Never revalue a response.
        if RESPONSE {
            value[i] += f64::from(expected);
        } else if factors.immediate {
            let next = normalized::<3>(std::array::from_fn(|a| next_regret[offset + a].max(0.0)));
            value[i] = f64::from((child[0] * next[0] + child[1] * next[1]) + child[2] * next[2]);
        } else {
            value[i] = f64::from(expected);
        }
    }
    let vector_cells = done * ACTIONS;
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    simd::pack::<ACTIONS>(
        &next_regret[..vector_cells],
        &next_average[..vector_cells],
        &mut regrets[..vector_cells],
        if record {
            &mut average[..vector_cells]
        } else {
            &mut []
        },
        regret_max,
        average_max,
    );
    scale[0] = pack_regret_with_max(
        &next_regret[vector_cells..],
        &mut regrets[vector_cells..],
        regret_max,
    );
    if !record {
        // The discount applies to all existing masses equally. Moving
        // just the shared scale preserves their relative probabilities.
        if scale[1] > 0.0 {
            scale[1] = (scale[1] * discount.average).max(f64::from_bits(1));
        }
        return;
    }
    let average_scale = pack_average_with_max(
        &next_average[vector_cells..],
        &mut average[vector_cells..],
        average_max,
    ) * reference;
    scale[1] = if average_max > 0.0 {
        average_scale.max(f64::from_bits(1))
    } else {
        0.0
    };
}

fn staging_f32(storage: &mut [f64], cells: usize) -> &mut [f32] {
    assert!(cells <= 2 * storage.len());
    // SAFETY: The borrowed storage is aligned for f32, initialized for its
    // full length, and every bit pattern is a valid float of either width.
    unsafe { std::slice::from_raw_parts_mut(storage.as_mut_ptr().cast(), cells) }
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
mod simd {
    use super::Factors;
    use core::arch::wasm32::*;

    #[inline]
    fn convert<const UNSIGNED: bool>(codes: v128) -> v128 {
        let extended = if UNSIGNED {
            i32x4_extend_low_u16x8(codes)
        } else {
            i32x4_extend_low_i16x8(codes)
        };
        f32x4_convert_i32x4(extended)
    }

    #[inline]
    fn codes<const ACTIONS: usize, const UNSIGNED: bool, T>(source: &[T]) -> [v128; 3] {
        const { assert!(size_of::<T>() == 2) };
        let first = &source[..8];
        // SAFETY: Eight packed cells cover the full vector.
        let front = unsafe { v128_load(first.as_ptr().cast()) };
        if ACTIONS == 2 {
            [
                convert::<UNSIGNED>(i16x8_shuffle::<0, 2, 4, 6, 0, 0, 0, 0>(front, front)),
                convert::<UNSIGNED>(i16x8_shuffle::<1, 3, 5, 7, 0, 0, 0, 0>(front, front)),
                f32x4_splat(0.0),
            ]
        } else {
            let tail = &source[8..12];
            // SAFETY: The four trailing cells cover all eight input bytes.
            let back = unsafe { v128_load64_zero(tail.as_ptr().cast()) };
            [
                convert::<UNSIGNED>(i16x8_shuffle::<0, 3, 6, 9, 0, 0, 0, 0>(front, back)),
                convert::<UNSIGNED>(i16x8_shuffle::<1, 4, 7, 10, 0, 0, 0, 0>(front, back)),
                convert::<UNSIGNED>(i16x8_shuffle::<2, 5, 8, 11, 0, 0, 0, 0>(front, back)),
            ]
        }
    }

    #[inline]
    fn policy<const ACTIONS: usize>(codes: [v128; 3]) -> [v128; 3] {
        let zero = f32x4_splat(0.0);
        let positive = codes.map(|x| f32x4_pmax(x, zero));
        let sum = f32x4_add(positive[0], positive[1]);
        let sum = if ACTIONS == 3 {
            f32x4_add(sum, positive[2])
        } else {
            sum
        };
        let reciprocal = f32x4_div(f32x4_splat(1.0), sum);
        let valid = f32x4_ge(sum, f32x4_splat(f32::MIN_POSITIVE));
        let uniform = f32x4_splat(1.0 / ACTIONS as f32);
        positive.map(|x| {
            let scaled =
                v128_bitselect(f32x4_splat(1.0), f32x4_mul(x, reciprocal), f32x4_eq(x, sum));
            v128_bitselect(scaled, uniform, valid)
        })
    }

    #[inline]
    fn load_f64(source: &[f64]) -> [v128; 2] {
        let source = &source[..4];
        // SAFETY: The checked slice holds two consecutive f64x2 vectors.
        unsafe {
            [
                v128_load(source.as_ptr().cast()),
                v128_load(source.as_ptr().add(2).cast()),
            ]
        }
    }

    #[inline]
    fn store_f64(out: &mut [f64], [low, high]: [v128; 2]) {
        let out = &mut out[..4];
        // SAFETY: The checked slice holds two consecutive f64x2 vectors.
        unsafe {
            v128_store(out.as_mut_ptr().cast(), low);
            v128_store(out.as_mut_ptr().add(2).cast(), high);
        }
    }

    #[inline]
    fn demote([low, high]: [v128; 2]) -> v128 {
        i32x4_shuffle::<0, 1, 4, 5>(f32x4_demote_f64x2_zero(low), f32x4_demote_f64x2_zero(high))
    }

    #[inline]
    fn promote(value: v128) -> [v128; 2] {
        [
            f64x2_promote_low_f32x4(value),
            f64x2_promote_low_f32x4(i64x2_shuffle::<1, 0>(value, value)),
        ]
    }

    #[inline]
    fn store_actions<const ACTIONS: usize>(out: &mut [f32], [a, b, c]: [v128; 3]) {
        let out = &mut out[..4 * ACTIONS];
        // SAFETY: The slice holds ACTIONS full vectors.
        unsafe {
            let dst = out.as_mut_ptr();
            v128_store(dst.cast(), a);
            v128_store(dst.add(4).cast(), b);
            if ACTIONS == 3 {
                v128_store(dst.add(8).cast(), c);
            }
        }
    }

    struct Quantizer {
        maximum: v128,
        codes: v128,
        factor: v128,
    }

    impl Quantizer {
        fn new(maximum: f32, codes: f32) -> Self {
            Self {
                maximum: f32x4_splat(maximum),
                codes: f32x4_splat(codes),
                factor: f32x4_splat(codes / maximum),
            }
        }

        #[inline]
        fn round<const AVERAGE: bool, const DIVIDE: bool>(&self, values: v128) -> v128 {
            let scaled = if DIVIDE {
                f32x4_mul(f32x4_div(values, self.maximum), self.codes)
            } else {
                f32x4_mul(values, self.factor)
            };
            let rounded = if AVERAGE {
                let minimum = v128_and(f32x4_gt(values, f32x4_splat(0.0)), f32x4_splat(1.0));
                f32x4_pmax(f32x4_nearest(f32x4_sqrt(scaled)), minimum)
            } else {
                f32x4_nearest(scaled)
            };
            i32x4_trunc_sat_f32x4(rounded)
        }

        #[inline]
        fn pack<const CELLS: usize, const AVERAGE: bool, const DIVIDE: bool, T>(
            &self,
            source: &[f32; CELLS],
            out: &mut [T; CELLS],
        ) {
            const { assert!(size_of::<T>() == 2 && (CELLS == 8 || CELLS == 12)) };
            let narrow = |a, b| {
                if AVERAGE {
                    u16x8_narrow_i32x4(a, b)
                } else {
                    i16x8_narrow_i32x4(a, b)
                }
            };
            // SAFETY: CELLS is 8 or 12, so the slice holds two or three
            // readable vectors and enough writable i16/u16 cells.
            unsafe {
                let a = self.round::<AVERAGE, DIVIDE>(v128_load(source.as_ptr().cast()));
                let b = self.round::<AVERAGE, DIVIDE>(v128_load(source.as_ptr().add(4).cast()));
                let ab = narrow(a, b);
                if CELLS == 8 {
                    let rows = i16x8_shuffle::<0, 4, 1, 5, 2, 6, 3, 7>(ab, ab);
                    v128_store(out.as_mut_ptr().cast(), rows);
                } else {
                    let c = self.round::<AVERAGE, DIVIDE>(v128_load(source.as_ptr().add(8).cast()));
                    let cc = narrow(c, c);
                    let head = i16x8_shuffle::<0, 4, 8, 1, 5, 9, 2, 6>(ab, cc);
                    let tail = i16x8_shuffle::<10, 3, 7, 11, 0, 0, 0, 0>(ab, cc);
                    v128_store(out.as_mut_ptr().cast(), head);
                    v128_store64_lane::<0>(tail, out.as_mut_ptr().add(8).cast());
                }
            }
        }
    }

    pub(super) fn pack<const ACTIONS: usize>(
        regret: &[f32],
        average: &[f32],
        regret_out: &mut [i16],
        average_out: &mut [u16],
        regret_max: f32,
        average_max: f32,
    ) {
        const R_CODES: f32 = super::REGRET_CODES as f32;
        const A_CODES_SQUARED: f32 = super::AVERAGE_CODES_SQUARED as f32;
        if regret_max == 0.0 {
            regret_out.fill(0);
        }
        if average_max == 0.0 {
            average_out.fill(0);
        }
        let regret_scale = Quantizer::new(regret_max, R_CODES);
        let average_scale = Quantizer::new(average_max, A_CODES_SQUARED);
        let fast =
            (R_CODES / regret_max).is_finite() && (A_CODES_SQUARED / average_max).is_finite();
        if ACTIONS == 2 {
            pack_blocks::<8>(
                regret,
                average,
                regret_out,
                average_out,
                regret_max,
                average_max,
                regret_scale,
                average_scale,
                fast,
            );
        } else {
            pack_blocks::<12>(
                regret,
                average,
                regret_out,
                average_out,
                regret_max,
                average_max,
                regret_scale,
                average_scale,
                fast,
            );
        }
    }

    #[inline]
    fn pack_blocks<const CELLS: usize>(
        regret: &[f32],
        average: &[f32],
        regret_out: &mut [i16],
        average_out: &mut [u16],
        regret_max: f32,
        average_max: f32,
        regret_scale: Quantizer,
        average_scale: Quantizer,
        fast: bool,
    ) {
        let regret = regret.as_chunks::<CELLS>().0;
        let average = average.as_chunks::<CELLS>().0;
        let regret_out = regret_out.as_chunks_mut::<CELLS>().0;
        let average_out = average_out.as_chunks_mut::<CELLS>().0;
        if fast {
            for (((r, a), r_out), a_out) in
                regret.iter().zip(average).zip(regret_out).zip(average_out)
            {
                regret_scale.pack::<CELLS, false, false, _>(r, r_out);
                average_scale.pack::<CELLS, true, false, _>(a, a_out);
            }
            return;
        }
        // Very small scales can overflow the reciprocal. Divide first, as
        // in scalar packing. Empty rows were cleared once before this loop.
        if regret_max != 0.0 {
            for (r, out) in regret.iter().zip(regret_out) {
                if (super::REGRET_CODES as f32 / regret_max).is_finite() {
                    regret_scale.pack::<CELLS, false, false, _>(r, out);
                } else {
                    regret_scale.pack::<CELLS, false, true, _>(r, out);
                }
            }
        }
        if average_max != 0.0 {
            for (a, out) in average.iter().zip(average_out) {
                if (super::AVERAGE_CODES_SQUARED as f32 / average_max).is_finite() {
                    average_scale.pack::<CELLS, true, false, _>(a, out);
                } else {
                    average_scale.pack::<CELLS, true, true, _>(a, out);
                }
            }
        }
    }

    pub(super) fn action_reaches<const ACTIONS: usize, const CHECK_ONLY: bool>(
        packed: &[i16],
        reach: &[f64],
        out: &mut [&mut [f64]; 3],
    ) -> usize {
        let width = reach.len() & !3;
        let limit = if CHECK_ONLY { 1 } else { ACTIONS };
        for i in (0..width).step_by(4) {
            let codes = codes::<ACTIONS, false, _>(&packed[i * ACTIONS..]);
            let sigma = policy::<ACTIONS>(codes);
            let [low, high] = load_f64(&reach[i..]);
            for (out, sigma) in out[..limit].iter_mut().zip(sigma) {
                let [a, b] = promote(sigma);
                store_f64(&mut out[i..], [f64x2_mul(low, a), f64x2_mul(high, b)]);
            }
        }
        width
    }

    pub(super) fn update<const ACTIONS: usize, const RESPONSE: bool, const RECORD: bool>(
        regrets: &[i16],
        average: &[u16],
        own: &[f64],
        children: [&[f64]; 3],
        values: &mut [f64],
        factors: Factors,
        next_regret: &mut [f32],
        next_average: &mut [f32],
    ) -> (usize, f32, f32) {
        let width = own.len() & !3;
        let zero = f32x4_splat(0.0);
        let min_positive = f32x4_splat(f32::MIN_POSITIVE);
        let weights = factors.weights.map(|w| f32x4_splat(w));
        let discount = [f32x4_splat(factors.positive), f32x4_splat(factors.negative)];
        let regret_unit = f32x4_splat(factors.regret_unit);
        let average_unit = f32x4_splat(factors.average_unit);
        let average_reach = f64x2_splat(factors.average_reach);
        let fold = f32x4_splat(factors.fold);
        let mut max_regret = zero;
        let mut max_average = zero;
        for i in (0..width).step_by(4) {
            let offset = i * ACTIONS;
            let regrets = codes::<ACTIONS, false, _>(&regrets[offset..]);

            let sigma = policy::<ACTIONS>(regrets);
            let first = f32x4_mul(demote(load_f64(&children[0][i..])), fold);
            let second = demote(load_f64(&children[1][i..]));
            let mut expected = f32x4_add(f32x4_mul(first, sigma[0]), f32x4_mul(second, sigma[1]));
            let third = if ACTIONS == 3 {
                let last = demote(load_f64(&children[2][i..]));
                expected = f32x4_add(expected, f32x4_mul(last, sigma[2]));
                last
            } else {
                zero
            };
            let mut r = [zero; 3];
            for (action, child) in [first, second, third].into_iter().enumerate().take(ACTIONS) {
                let delta = f32x4_mul(f32x4_sub(child, expected), weights[action]);
                let changed = f32x4_add(f32x4_mul(regrets[action], regret_unit), delta);
                let discount = v128_bitselect(discount[0], discount[1], f32x4_ge(changed, zero));
                r[action] = f32x4_mul(changed, discount);
                max_regret = f32x4_pmax(max_regret, f32x4_abs(r[action]));
            }
            if RECORD {
                let average = codes::<ACTIONS, true, _>(&average[offset..]);
                let [low, high] = load_f64(&own[i..]).map(|w| f64x2_mul(w, average_reach));
                let reach_positive = i32x4_shuffle::<0, 2, 4, 6>(
                    f64x2_gt(low, f64x2_splat(0.0)),
                    f64x2_gt(high, f64x2_splat(0.0)),
                );
                let reach = v128_bitselect(
                    f32x4_pmax(demote([low, high]), min_positive),
                    zero,
                    reach_positive,
                );

                let mut a = [zero; 3];
                for action in 0..ACTIONS {
                    let code = average[action];
                    let old = f32x4_mul(f32x4_mul(code, code), average_unit);
                    let mass = f32x4_add(old, f32x4_mul(reach, sigma[action]));
                    let mut support = v128_and(reach_positive, f32x4_gt(sigma[action], zero));
                    if factors.previous_average {
                        support = v128_or(support, f32x4_gt(code, zero));
                    }
                    a[action] = v128_bitselect(f32x4_pmax(mass, min_positive), mass, support);
                    max_average = f32x4_pmax(max_average, a[action]);
                }
                store_actions::<ACTIONS>(&mut next_average[offset..], a);
            }
            if !RESPONSE && factors.immediate {
                let next = policy::<3>(r);
                expected = f32x4_add(
                    f32x4_add(f32x4_mul(first, next[0]), f32x4_mul(second, next[1])),
                    f32x4_mul(third, next[2]),
                );
            }
            let [mut low, mut high] = promote(expected);
            if RESPONSE {
                let [old_low, old_high] = load_f64(&values[i..]);
                low = f64x2_add(old_low, low);
                high = f64x2_add(old_high, high);
            }
            store_f64(&mut values[i..], [low, high]);

            store_actions::<ACTIONS>(&mut next_regret[offset..], r);
        }
        (
            width,
            horizontal_max(max_regret),
            horizontal_max(max_average),
        )
    }

    #[inline]
    fn horizontal_max(value: v128) -> f32 {
        let pairs = f32x4_pmax(value, i64x2_shuffle::<1, 0>(value, value));
        f32x4_extract_lane::<0>(pairs).max(f32x4_extract_lane::<1>(pairs))
    }
}

#[cfg(test)]
mod tests {
    use super::average_weight;
    #[test]
    fn rotate_all_river_groups_and_resume_full_averaging() {
        for id in 0..6 {
            assert_eq!(average_weight(None, id), 1.0);
            assert_eq!(average_weight(Some(1), id), 1.0);
            assert_eq!(average_weight(Some(44), id), 1.0);
            for first in (2..=43).step_by(3) {
                let weights = [0, 1, 2].map(|offset| average_weight(Some(first + offset), id));
                assert_eq!(weights.iter().filter(|&&w| w == 3.0).count(), 1);
                assert_eq!(weights.iter().sum::<f64>(), 3.0);
            }
        }
        for t in 2..=43 {
            assert_eq!(
                (0..3)
                    .filter(|&id| average_weight(Some(t), id) > 0.0)
                    .count(),
                1
            );
        }
    }
}
