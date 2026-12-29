//! Block-floating storage for one public decision. Regrets and averages have
//! independent maxima. Calculations use f64 after expanding the stored cells.

pub(super) mod fast;

const REGRET_CODES: f64 = i16::MAX as f64;
const AVERAGE_CODES_SQUARED: f64 = (u16::MAX as f64) * (u16::MAX as f64);

fn maximum<const SIGNED: bool>(source: &[f64]) -> f64 {
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    let (maximum, source) = simd::maximum::<SIGNED>(source);
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    let maximum = 0.0;

    source.iter().fold(maximum, |maximum, &value| {
        maximum.max(if SIGNED { value.abs() } else { value })
    })
}

pub(super) fn pack_regret(source: &[f64], out: &mut [i16]) -> f64 {
    debug_assert_eq!(source.len(), out.len());
    let scale = maximum::<true>(source);
    if scale == 0.0 {
        out.fill(0);
        return scale;
    }
    let factor = REGRET_CODES / scale;
    if factor.is_finite() {
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        let start = simd::pack_regret(source, out, factor);
        #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
        let start = 0;
        for (&value, code) in source[start..].iter().zip(&mut out[start..]) {
            *code = (value * factor).round_ties_even() as i16;
        }
    } else {
        // An exceptionally small node can still hold meaningful relative regrets.
        for (&value, code) in source.iter().zip(out) {
            *code = (value / scale * REGRET_CODES).round_ties_even() as i16;
        }
    }
    scale
}

// Square-root codes retain much smaller average masses than linear u16s.
// Give each positive source at least code 1 so a low-reach hand keeps support.
fn average_code(value: f64, squared_code: f64) -> u16 {
    squared_code
        .sqrt()
        .round_ties_even()
        .max(f64::from(u8::from(value > 0.0))) as u16
}

pub(super) fn pack_average(source: &[f64], out: &mut [u16]) -> f64 {
    debug_assert_eq!(source.len(), out.len());
    let scale = maximum::<false>(source);
    if scale == 0.0 {
        out.fill(0);
        return scale;
    }
    let factor = AVERAGE_CODES_SQUARED / scale;
    if factor.is_finite() {
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        let start = simd::pack_average(source, out, factor);
        #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
        let start = 0;
        for (&value, code) in source[start..].iter().zip(&mut out[start..]) {
            *code = average_code(value, value * factor);
        }
    } else {
        for (&value, code) in source.iter().zip(out) {
            *code = average_code(value, value / scale * AVERAGE_CODES_SQUARED);
        }
    }
    scale
}

pub(super) fn unpack_regret(source: &[i16], scale: f64, out: &mut [f64]) {
    debug_assert_eq!(source.len(), out.len());
    if scale == 0.0 {
        out.fill(0.0);
        return;
    }
    let unit = scale / REGRET_CODES;
    if unit.is_normal() && scale < f64::MAX / 2.0 {
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        let start = simd::unpack_regret(source, unit, out);
        #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
        let start = 0;
        for (&code, value) in source[start..].iter().zip(&mut out[start..]) {
            *value = f64::from(code) * unit;
        }
    } else {
        for (&code, value) in source.iter().zip(out) {
            *value = (f64::from(code) / REGRET_CODES) * scale;
        }
    }
}

pub(super) fn unpack_average(source: &[u16], scale: f64, out: &mut [f64]) {
    debug_assert_eq!(source.len(), out.len());
    if scale == 0.0 {
        out.fill(0.0);
        return;
    }
    let unit = scale / AVERAGE_CODES_SQUARED;
    if unit.is_normal() && scale < f64::MAX / 2.0 {
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        let start = simd::unpack_average(source, unit, out);
        #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
        let start = 0;
        for (&code, value) in source[start..].iter().zip(&mut out[start..]) {
            let code = f64::from(code);
            *value = (code * code) * unit;
        }
    } else {
        for (&code, value) in source.iter().zip(out) {
            let square = f64::from(code) * f64::from(code);
            let decoded = (square / AVERAGE_CODES_SQUARED) * scale;
            *value = if code > 0 {
                decoded.max(f64::from_bits(1))
            } else {
                0.0
            };
        }
    }
}

pub(super) fn policy(source: &[u16], scale: f64, out: &mut [f64], actions: usize) {
    if scale == 0.0 {
        out.fill(1.0 / actions as f64);
        return;
    }
    // The node scale cancels out when normalizing. Using the squared codes
    // directly also prevents underflow for positive rows on exceptionally
    // low-reach branches. Both qualification and views use this policy.
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    let start = match actions {
        2 => simd::policy_two(source, out),
        3 => simd::policy_three(source, out),
        _ => 0,
    };
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    let start = 0;
    let out = &mut out[start..];
    unpack_average(&source[start..], AVERAGE_CODES_SQUARED, out);
    match actions {
        2 => normalize(out.as_chunks_mut::<2>().0),
        3 => normalize(out.as_chunks_mut::<3>().0),
        _ => {
            for row in out.chunks_exact_mut(actions) {
                let sum = row.iter().sum::<f64>();
                if sum > 0.0 {
                    for value in row {
                        *value /= sum;
                    }
                } else {
                    row.fill(1.0 / actions as f64);
                }
            }
        }
    }
}

#[inline]
fn normalize<const ACTIONS: usize>(rows: &mut [[f64; ACTIONS]]) {
    for row in rows {
        let sum = row.iter().sum::<f64>();
        *row = if sum > 0.0 {
            row.map(|value| value / sum)
        } else {
            [1.0 / ACTIONS as f64; ACTIONS]
        };
    }
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
mod simd {
    use core::arch::wasm32::*;

    #[inline]
    fn load_pair(pair: &[f64; 2]) -> v128 {
        // SAFETY: The pair covers sixteen readable bytes. Unaligned loads are valid.
        unsafe { v128_load(pair.as_ptr().cast()) }
    }

    pub(super) fn maximum<const SIGNED: bool>(source: &[f64]) -> (f64, &[f64]) {
        let (blocks, tail) = source.as_chunks::<4>();
        let mut first = f64x2_splat(0.0);
        let mut second = first;
        for block in blocks {
            let (pairs, _) = block.as_chunks::<2>();
            let [a, b] = [load_pair(&pairs[0]), load_pair(&pairs[1])];
            first = f64x2_pmax(first, if SIGNED { f64x2_abs(a) } else { a });
            second = f64x2_pmax(second, if SIGNED { f64x2_abs(b) } else { b });
        }
        let both = f64x2_pmax(first, second);
        (
            f64x2_extract_lane::<0>(both).max(f64x2_extract_lane::<1>(both)),
            tail,
        )
    }

    #[inline]
    fn pack<const AVERAGE: bool>(values: &[f64; 8], factor: v128) -> v128 {
        let (pairs, _) = values.as_chunks::<2>();
        let [a, b, c, d] = [0, 1, 2, 3].map(|i| {
            let value = load_pair(&pairs[i]);
            let scaled = f64x2_mul(value, factor);
            let rounded = if AVERAGE {
                let positive = f64x2_gt(value, f64x2_splat(0.0));
                let minimum = v128_and(positive, f64x2_splat(1.0));
                f64x2_max(f64x2_nearest(f64x2_sqrt(scaled)), minimum)
            } else {
                f64x2_nearest(scaled)
            };
            i32x4_trunc_sat_f64x2_zero(rounded)
        });
        let low = i64x2_shuffle::<0, 2>(a, b);
        let high = i64x2_shuffle::<0, 2>(c, d);
        if AVERAGE {
            u16x8_narrow_i32x4(low, high)
        } else {
            i16x8_narrow_i32x4(low, high)
        }
    }

    pub(super) fn pack_regret(source: &[f64], out: &mut [i16], factor: f64) -> usize {
        let factor = f64x2_splat(factor);
        for (values, codes) in source
            .as_chunks::<8>()
            .0
            .iter()
            .zip(out.as_chunks_mut::<8>().0)
        {
            // SAFETY: Eight 16-bit cells cover the entire sixteen-byte store.
            unsafe { v128_store(codes.as_mut_ptr().cast(), pack::<false>(values, factor)) };
        }
        source.len() & !7
    }

    pub(super) fn pack_average(source: &[f64], out: &mut [u16], factor: f64) -> usize {
        let factor = f64x2_splat(factor);
        for (values, codes) in source
            .as_chunks::<8>()
            .0
            .iter()
            .zip(out.as_chunks_mut::<8>().0)
        {
            // SAFETY: Eight 16-bit cells cover the entire sixteen-byte store.
            unsafe { v128_store(codes.as_mut_ptr().cast(), pack::<true>(values, factor)) };
        }
        source.len() & !7
    }

    #[inline]
    fn unpack<const AVERAGE: bool>(codes: v128, unit: v128, out: &mut [f64; 8]) {
        let (low, high) = if AVERAGE {
            (
                i32x4_extend_low_u16x8(codes),
                i32x4_extend_high_u16x8(codes),
            )
        } else {
            (
                i32x4_extend_low_i16x8(codes),
                i32x4_extend_high_i16x8(codes),
            )
        };
        let groups = [
            low,
            i64x2_shuffle::<1, 0>(low, low),
            high,
            i64x2_shuffle::<1, 0>(high, high),
        ];
        for (codes, pair) in groups.into_iter().zip(out.as_chunks_mut::<2>().0) {
            let values = f64x2_convert_low_i32x4(codes);
            let values = if AVERAGE {
                f64x2_mul(values, values)
            } else {
                values
            };
            // SAFETY: The pair covers all sixteen output bytes.
            unsafe { v128_store(pair.as_mut_ptr().cast(), f64x2_mul(values, unit)) };
        }
    }

    // u16 squares and their two- or three-term sums are exactly
    // representable in f64. Divide each lane by its own row denominator,
    // with the same uniform convention on empty rows.
    #[inline]
    fn squared_pair(codes: v128) -> v128 {
        let values = f64x2_convert_low_i32x4(codes);
        f64x2_mul(values, values)
    }

    #[inline]
    fn probability(pair: v128, total: v128, uniform: v128) -> v128 {
        let live = f64x2_gt(total, f64x2_splat(0.0));
        v128_bitselect(f64x2_div(pair, total), uniform, live)
    }

    pub(super) fn policy_two(source: &[u16], out: &mut [f64]) -> usize {
        let (codes, tail) = source.as_chunks::<8>();
        let uniform = f64x2_splat(0.5);
        for (codes, values) in codes.iter().zip(out.as_chunks_mut::<8>().0) {
            // SAFETY: Each input block covers sixteen readable bytes.
            let packed = unsafe { v128_load(codes.as_ptr().cast()) };
            let low = i32x4_extend_low_u16x8(packed);
            let high = i32x4_extend_high_u16x8(packed);
            let rows = [
                low,
                i64x2_shuffle::<1, 0>(low, low),
                high,
                i64x2_shuffle::<1, 0>(high, high),
            ];
            for (codes, out) in rows.into_iter().zip(values.as_chunks_mut::<2>().0) {
                let squares = squared_pair(codes);
                let total = f64x2_add(squares, i64x2_shuffle::<1, 0>(squares, squares));
                let output = probability(squares, total, uniform);
                // SAFETY: Each two-action row covers all sixteen output bytes.
                unsafe { v128_store(out.as_mut_ptr().cast(), output) };
            }
        }
        source.len() - tail.len()
    }

    pub(super) fn policy_three(source: &[u16], out: &mut [f64]) -> usize {
        let (codes, tail) = source.as_chunks::<6>();
        let uniform = f64x2_splat(1.0 / 3.0);
        for (codes, values) in codes.iter().zip(out.as_chunks_mut::<6>().0) {
            // SAFETY: Exactly six u16 cells are exposed by the two unaligned
            // loads. The three output pairs each cover sixteen writable bytes.
            unsafe {
                let first = i32x4_extend_low_u16x8(v128_load64_zero(codes.as_ptr().cast()));
                let rest = i32x4_extend_low_u16x8(v128_load32_zero(codes.as_ptr().add(4).cast()));
                let a = squared_pair(i32x4_shuffle::<0, 3, 0, 0>(first, rest));
                let b = squared_pair(i32x4_shuffle::<1, 4, 0, 0>(first, rest));
                let c = squared_pair(i32x4_shuffle::<2, 5, 0, 0>(first, rest));
                let total = f64x2_add(f64x2_add(a, b), c);
                let a = probability(a, total, uniform);
                let b = probability(b, total, uniform);
                let c = probability(c, total, uniform);
                let pairs = [
                    i64x2_shuffle::<0, 2>(a, b),
                    i64x2_shuffle::<0, 3>(c, a),
                    i64x2_shuffle::<1, 3>(b, c),
                ];
                for (pair, output) in pairs.into_iter().zip(values.as_chunks_mut::<2>().0) {
                    v128_store(output.as_mut_ptr().cast(), pair);
                }
            }
        }
        source.len() - tail.len()
    }

    pub(super) fn unpack_regret(source: &[i16], unit: f64, out: &mut [f64]) -> usize {
        let unit = f64x2_splat(unit);
        for (codes, values) in source
            .as_chunks::<8>()
            .0
            .iter()
            .zip(out.as_chunks_mut::<8>().0)
        {
            // SAFETY: Eight 16-bit cells cover all sixteen input bytes.
            unpack::<false>(unsafe { v128_load(codes.as_ptr().cast()) }, unit, values);
        }
        source.len() & !7
    }

    pub(super) fn unpack_average(source: &[u16], unit: f64, out: &mut [f64]) -> usize {
        let unit = f64x2_splat(unit);
        for (codes, values) in source
            .as_chunks::<8>()
            .0
            .iter()
            .zip(out.as_chunks_mut::<8>().0)
        {
            // SAFETY: Eight 16-bit cells cover all sixteen input bytes.
            unpack::<true>(unsafe { v128_load(codes.as_ptr().cast()) }, unit, values);
        }
        source.len() & !7
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn regrets_round_to_nearest_even_and_keep_signed_range() {
        let source = [
            -32767.0, -16383.5, -1.5, -0.5, 0.0, 0.5, 1.5, 16383.5, 32767.0,
        ];
        let mut codes = [0; 9];
        let scale = pack_regret(&source, &mut codes);
        assert_eq!(scale, 32767.0);
        assert_eq!(codes, [-32767, -16384, -2, 0, 0, 0, 2, 16384, 32767]);
        let mut decoded = [0.0; 9];
        unpack_regret(&codes, scale, &mut decoded);
        assert_eq!(decoded, codes.map(f64::from));
    }

    #[test]
    fn average_codec_keeps_positive_support_and_normalizes_frozen_rows() {
        let source = [
            1.0, 0.25, 0.0, 1e-8, 4e-8, 0.0, 0.0, 0.0, 0.0, 1e-50, 0.0, 0.0,
        ];
        let mut codes = [0; 12];
        let scale = pack_average(&source, &mut codes);
        assert_eq!(codes, [65535, 32768, 0, 7, 13, 0, 0, 0, 0, 1, 0, 0]);
        let mut decoded = [0.0; 12];
        unpack_average(&codes, scale, &mut decoded);
        let unit = scale / AVERAGE_CODES_SQUARED;
        assert_eq!(
            decoded,
            codes.map(|code| f64::from(code) * f64::from(code) * unit)
        );
        assert_eq!(
            source.map(|value| value > 0.0),
            decoded.map(|value| value > 0.0)
        );

        policy(&codes, scale, &mut decoded, 3);
        assert!((decoded[0] - 0.8).abs() < 1e-5);
        assert!((decoded[1] - 0.2).abs() < 1e-5);
        assert_eq!(&decoded[3..6], &[49.0 / 218.0, 169.0 / 218.0, 0.0]);
        assert_eq!(&decoded[6..9], &[1.0 / 3.0; 3]);
        assert_eq!(&decoded[9..], &[1.0, 0.0, 0.0]);
        for row in decoded.chunks_exact(3) {
            assert!((row.iter().sum::<f64>() - 1.0).abs() < 1e-14);
        }
    }

    #[test]
    fn frozen_policy_matches_scalar_division_for_each_row() {
        for actions in [2, 3] {
            // Four rows use SIMD in both layouts. The fifth tests a tail.
            let choices = [0, 1, 563, u16::MAX];
            let mut codes: Vec<_> = (0..actions * 5)
                .map(|i| choices[i % choices.len()])
                .collect();
            codes[..actions].fill(0);
            codes[actions..2 * actions].fill(0);
            codes[actions] = u16::MAX;
            let mut actual = vec![f64::NAN; codes.len()];
            policy(&codes, f64::from_bits(1), &mut actual, actions);
            let mut expected: Vec<_> = codes.iter().map(|&code| f64::from(code).powi(2)).collect();
            for row in expected.chunks_exact_mut(actions) {
                let total = row.iter().sum::<f64>();
                if total == 0.0 {
                    row.fill(1.0 / actions as f64);
                } else {
                    for value in row {
                        *value /= total;
                    }
                }
            }
            assert_eq!(
                actual.into_iter().map(f64::to_bits).collect::<Vec<_>>(),
                expected.into_iter().map(f64::to_bits).collect::<Vec<_>>()
            );
        }
    }

    #[test]
    fn codecs_clear_stale_cells_and_handle_subnormal_scales() {
        let mut regrets = [1; 2];
        let mut average = [1; 2];
        let mut out = [f64::NAN; 2];
        assert_eq!(pack_regret(&[0.0; 2], &mut regrets), 0.0);
        assert_eq!(pack_average(&[0.0; 2], &mut average), 0.0);
        assert_eq!(regrets, [0; 2]);
        assert_eq!(average, [0; 2]);
        policy(&average, 0.0, &mut out, 2);
        assert_eq!(out, [0.5; 2]);

        let small = f64::from_bits(2);
        let scale = pack_regret(&[-small, small], &mut regrets);
        unpack_regret(&regrets, scale, &mut out);
        assert_eq!(out, [-small, small]);
        let scale = pack_average(&[small, f64::from_bits(1)], &mut average);
        unpack_average(&average, scale, &mut out);
        assert_eq!(out, [small, f64::from_bits(1)]);
        policy(&average, scale, &mut out, 2);
        assert!((out[0] - 2.0 / 3.0).abs() < 1e-5);
        assert!((out[1] - 1.0 / 3.0).abs() < 1e-5);
    }
}
