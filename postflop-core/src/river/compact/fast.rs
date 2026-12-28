//! Quantize the updated f32 training rows. Frozen policy interpretation still
//! uses exact squared codes and f64 normalization.

const REGRET_CODES: f32 = i16::MAX as f32;
const AVERAGE_CODES_SQUARED: f32 = (u16::MAX as f32) * (u16::MAX as f32);

/// `maximum` is the largest absolute regret in the supplied node.
pub(in crate::river) fn pack_regret_with_max(source: &[f32], out: &mut [i16], maximum: f32) -> f64 {
    debug_assert_eq!(source.len(), out.len());
    debug_assert!(maximum.is_finite() && maximum >= 0.0);
    if maximum == 0.0 {
        out.fill(0);
        return 0.0;
    }

    let factor = REGRET_CODES / maximum;
    if factor.is_finite() {
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        let start = simd::pack_regret(source, out, factor);
        #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
        let start = 0;
        for (&value, code) in source[start..].iter().zip(&mut out[start..]) {
            *code = (value * factor).round_ties_even() as i16;
        }
    } else {
        // Relative regrets can be represented even if their scale is subnormal.
        for (&value, code) in source.iter().zip(out) {
            *code = (value / maximum * REGRET_CODES).round_ties_even() as i16;
        }
    }
    f64::from(maximum)
}

#[inline]
fn average_code(value: f32, squared_code: f32) -> u16 {
    squared_code
        .sqrt()
        .round_ties_even()
        .max(f32::from(u8::from(value > 0.0))) as u16
}

/// `maximum` is the largest average mass in the supplied node. A positive
/// source receives at least code 1 so quantization preserves its support.
pub(in crate::river) fn pack_average_with_max(
    source: &[f32],
    out: &mut [u16],
    maximum: f32,
) -> f64 {
    debug_assert_eq!(source.len(), out.len());
    debug_assert!(maximum.is_finite() && maximum >= 0.0);
    if maximum == 0.0 {
        out.fill(0);
        return 0.0;
    }

    let factor = AVERAGE_CODES_SQUARED / maximum;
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
            *code = average_code(value, value / maximum * AVERAGE_CODES_SQUARED);
        }
    }
    f64::from(maximum)
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
mod simd {
    use core::arch::wasm32::*;

    #[inline]
    fn pack_four<const AVERAGE: bool>(values: &[f32; 4], factor: v128) -> v128 {
        // SAFETY: Four f32 cells cover the full, possibly unaligned load.
        let values = unsafe { v128_load(values.as_ptr().cast()) };
        let scaled = f32x4_mul(values, factor);
        let rounded = if AVERAGE {
            let positive = f32x4_gt(values, f32x4_splat(0.0));
            let minimum = v128_and(positive, f32x4_splat(1.0));
            f32x4_pmax(f32x4_nearest(f32x4_sqrt(scaled)), minimum)
        } else {
            f32x4_nearest(scaled)
        };
        i32x4_trunc_sat_f32x4(rounded)
    }

    pub(super) fn pack_regret(source: &[f32], out: &mut [i16], factor: f32) -> usize {
        let factor = f32x4_splat(factor);
        for (values, codes) in source
            .as_chunks::<8>()
            .0
            .iter()
            .zip(out.as_chunks_mut::<8>().0)
        {
            let halves = values.as_chunks::<4>().0;
            let low = pack_four::<false>(&halves[0], factor);
            let high = pack_four::<false>(&halves[1], factor);
            // SAFETY: Eight i16 cells cover all sixteen output bytes.
            unsafe { v128_store(codes.as_mut_ptr().cast(), i16x8_narrow_i32x4(low, high)) };
        }
        source.len() & !7
    }

    pub(super) fn pack_average(source: &[f32], out: &mut [u16], factor: f32) -> usize {
        let factor = f32x4_splat(factor);
        for (values, codes) in source
            .as_chunks::<8>()
            .0
            .iter()
            .zip(out.as_chunks_mut::<8>().0)
        {
            let halves = values.as_chunks::<4>().0;
            let low = pack_four::<true>(&halves[0], factor);
            let high = pack_four::<true>(&halves[1], factor);
            // SAFETY: Eight u16 cells cover all sixteen output bytes.
            unsafe { v128_store(codes.as_mut_ptr().cast(), u16x8_narrow_i32x4(low, high)) };
        }
        source.len() & !7
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quantizes_vector_blocks_and_scalar_tail() {
        let regrets = [
            -32767.0, -16383.5, -1.5, -0.5, 0.0, 0.5, 1.5, 16383.5, 32767.0,
        ];
        let mut signed = [0; 9];
        assert_eq!(
            pack_regret_with_max(&regrets, &mut signed, 32767.0),
            32767.0
        );
        assert_eq!(signed, [-32767, -16384, -2, 0, 0, 0, 2, 16384, 32767]);

        let tiny = f32::from_bits(1);
        let average = [1.0, 0.25, 0.0, 1e-8, 4e-8, 0.0, tiny, 0.0, tiny];
        let mut unsigned = [0; 9];
        assert_eq!(pack_average_with_max(&average, &mut unsigned, 1.0), 1.0);
        assert_eq!(unsigned, [65535, 32768, 0, 7, 13, 0, 1, 0, 1]);
    }

    #[test]
    fn preserves_relative_values_with_subnormal_scales() {
        let tiny = f32::from_bits(1);
        let scale = f32::from_bits(2);
        let mut signed = [1; 3];
        assert_eq!(
            pack_regret_with_max(&[-scale, tiny, scale], &mut signed, scale),
            f64::from(scale)
        );
        assert_eq!(signed, [-32767, 16384, 32767]);

        let mut unsigned = [1; 3];
        assert_eq!(
            pack_average_with_max(&[scale, tiny, 0.0], &mut unsigned, scale),
            f64::from(scale)
        );
        assert_eq!(unsigned, [65535, 46340, 0]);

        assert_eq!(pack_regret_with_max(&[0.0; 3], &mut signed, 0.0), 0.0);
        assert_eq!(pack_average_with_max(&[0.0; 3], &mut unsigned, 0.0), 0.0);
        assert_eq!(signed, [0; 3]);
        assert_eq!(unsigned, [0; 3]);
    }
}
