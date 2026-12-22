//! Replays the recorded 128-combo solve, then evaluates decoded averages.
//! From the repository root, run:
//! RAYON_NUM_THREADS=9 cargo test --release --manifest-path postflop-core/Cargo.toml \
//!   --features parallel --lib river::codec:: -- --ignored --nocapture

use super::{RiverSolve, SolveOptions, TrainingSchedule};
use serde_json::{json, Value};

#[derive(Clone, Copy)]
enum Codec {
    F32,
    NodeU16,
    RowMaxU16,
    SimplexU16,
    SimplexU8,
    ConditionalU16,
}

impl Codec {
    const ALL: [Self; 6] = [
        Self::F32,
        Self::NodeU16,
        Self::RowMaxU16,
        Self::SimplexU16,
        Self::SimplexU8,
        Self::ConditionalU16,
    ];

    fn name(self) -> &'static str {
        match self {
            Self::F32 => "cell-f32",
            Self::NodeU16 => "node-u16",
            Self::RowMaxU16 => "row-max-u16-frozen",
            Self::SimplexU16 => "simplex-omit-last-u16-frozen",
            Self::SimplexU8 => "simplex-omit-last-u8-frozen",
            Self::ConditionalU16 => "conditional-sqrt-u16-frozen",
        }
    }

    fn payload_bytes(self, rows: usize, actions: usize) -> usize {
        match self {
            Self::F32 => rows * actions * size_of::<f32>(),
            Self::NodeU16 => rows * actions * size_of::<u16>() + size_of::<f32>(),
            Self::RowMaxU16 => rows * actions * size_of::<u16>(),
            Self::SimplexU16 | Self::ConditionalU16 => rows * (actions - 1) * size_of::<u16>(),
            Self::SimplexU8 => rows * (actions - 1) * size_of::<u8>(),
        }
    }

    fn zero_bitmap_bytes(self, rows: usize) -> usize {
        // An all-zero simplex payload also means a pure last action. A
        // bitmap lets zero averages retain the solver's exact uniform fallback.
        match self {
            Self::SimplexU16 | Self::SimplexU8 | Self::ConditionalU16 => rows.div_ceil(8),
            _ => 0,
        }
    }

    fn decode_row(self, row: &[f64], out: &mut [f64], node_scale: f64) {
        match self {
            Self::F32 => {
                for (&source, target) in row.iter().zip(out.iter_mut()) {
                    *target = f64::from(source as f32);
                }
            }
            Self::NodeU16 => {
                for (&source, target) in row.iter().zip(out.iter_mut()) {
                    *target = f64::from(quantize_u16(source, node_scale)) * node_scale;
                }
            }
            Self::RowMaxU16 => {
                // The row scale cancels during normalization and needs no storage.
                let row_scale = maximum(row) / f64::from(u16::MAX);
                for (&source, target) in row.iter().zip(out.iter_mut()) {
                    *target = f64::from(quantize_u16(source, row_scale));
                }
            }
            Self::SimplexU16 => decode_simplex(row, out, u32::from(u16::MAX)),
            Self::SimplexU8 => decode_simplex(row, out, u32::from(u8::MAX)),
            Self::ConditionalU16 => decode_conditional(row, out),
        }
    }
}

fn maximum(values: &[f64]) -> f64 {
    values.iter().copied().fold(0.0, f64::max)
}

fn quantize_u16(value: f64, scale: f64) -> u16 {
    if scale > 0.0 {
        (value / scale).round_ties_even() as u16
    } else {
        0
    }
}

fn decode_simplex(row: &[f64], out: &mut [f64], levels: u32) {
    let total = row.iter().sum::<f64>();
    if total == 0.0 {
        out.fill(0.0);
        return;
    }

    // Round cumulative action probabilities. Consecutive differences are
    // nonnegative counts, and the omitted count is recovered from their sum.
    let (last, stored) = out.split_last_mut().unwrap();
    let mut prefix = 0.0;
    let mut previous = 0;
    for (&source, target) in row.iter().zip(stored) {
        prefix += source;
        let bound = (prefix / total * f64::from(levels)).round_ties_even() as u32;
        *target = f64::from(bound - previous);
        previous = bound;
    }
    *last = f64::from(levels - previous);
}

// Split the remaining mass between this action and all later actions.
// The high bit names the larger side, leaving 15 bits for the square
// root of twice the smaller share. Reserve zero for exact zero.
fn encode_split(first: f64, rest: f64) -> u16 {
    let smaller = first.min(rest);
    let code = if smaller == 0.0 {
        0
    } else {
        ((2.0 * smaller / (first + rest)).sqrt() * 32767.0)
            .round_ties_even()
            .max(1.0) as u16
    };
    code | (u16::from(first > rest) << 15)
}

fn decode_conditional(row: &[f64], out: &mut [f64]) {
    if row.iter().all(|&v| v == 0.0) {
        out.fill(0.0);
        return;
    }
    let (last, stored) = out.split_last_mut().unwrap();
    let mut remaining = 1.0;
    for (i, value) in stored.iter_mut().enumerate() {
        let code = encode_split(row[i], row[i + 1..].iter().sum());
        let small = 0.5 * (f64::from(code & 0x7fff) / 32767.0).powi(2);
        let (current, rest) = if code & 0x8000 == 0 {
            (small, 1.0 - small)
        } else {
            (1.0 - small, small)
        };
        *value = remaining * current;
        remaining *= rest;
    }
    *last = remaining;
}

#[test]
fn conditional_codec_preserves_support_and_zero_row_fallback() {
    for row in [
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0],
        [1.0, 1e-32, 1e-100],
        [1e-45, 0.0, 1.0],
        [0.2, 0.3, 0.5],
    ] {
        let mut out = [f64::NAN; 3];
        decode_conditional(&row, &mut out);
        assert_eq!(row.map(|w| w > 0.0), out.map(|w| w > 0.0));
        let total = row.iter().sum::<f64>();
        assert!((out.iter().sum::<f64>() - total).abs() < 1e-14);
        for (source, decoded) in row.into_iter().zip(out) {
            assert!((source - decoded).abs() < 4e-5);
        }
    }
}

#[test]
#[ignore = "trains the recorded 128-combo flop and evaluates six decoded policies"]
fn average_codec_probe() {
    probe(TrainingSchedule::WideFlopDense, None);
}

#[test]
#[ignore = "quantizes the 196-update batched solve and checks both best responses"]
fn batched_average_codec_probe() {
    probe(
        TrainingSchedule::WideFlopBatched,
        Some((
            196,
            "53c173d6c56e9e7c8cb6c6db53b9450e0510f34e1f62df2fdc2ff19e386219de",
        )),
    );
}

fn probe(schedule: TrainingSchedule, pinned: Option<(u32, &str)>) {
    let record: Value = serde_json::from_str(include_str!(
        "../../../data/postflop/dcfr-wide-2026-12-19.json"
    ))
    .unwrap();
    let reference = &record["flops"]["series128"];
    let expected = &reference["snapshot"];
    let game = serde_json::from_value(record["fixtures"]["128"].clone()).unwrap();
    let options = SolveOptions {
        target_pot_fraction: expected["quality"]["requestedPotFraction"]
            .as_f64()
            .unwrap(),
        memory_budget_bytes: reference["memoryBudgetBytes"].as_u64().unwrap(),
    };
    let (iterations, key) = pinned.unwrap_or_else(|| {
        (
            u32::try_from(expected["iterations"].as_u64().unwrap()).unwrap(),
            expected["strategyKey"].as_str().unwrap(),
        )
    });
    let mut solve = RiverSolve::with_schedule(game, options, schedule)
        .expect("build the complete 128-combo fixture");
    while solve.iterations() < iterations {
        let batch = (iterations - solve.iterations()).min(64);
        solve.step(batch).expect("train the reference fixture");
    }

    let baseline = solve.check().expect("qualify the reference average");
    assert!(baseline.quality.qualified);
    assert_eq!(
        baseline.strategy_key.as_str(),
        key,
        "the native solve must reproduce the recorded source policy"
    );

    // Training is complete. Reuse the regret allocation for the decoded
    // candidates, all of which start from the same original f64 average.
    let original = std::mem::take(&mut solve.average);
    solve.average = std::mem::take(&mut solve.regrets);
    let mut results = Vec::new();
    for codec in Codec::ALL {
        let mut payload_bytes = 0;
        let mut zero_bitmap_bytes = 0;
        let mut zeroed_positive_rows = 0;
        let mut zeroed_positive_actions = 0_u64;
        let mut max_row_error = 0.0_f64;
        for node in &solve.nodes {
            let Some(actor) = node.state.to_act else {
                continue;
            };
            let actions = node.actions.len();
            let rows = solve.game.spec.ranges[actor as usize].len();
            let span = node.offset..node.offset + rows * actions;
            let source = &original[span.clone()];
            let target = &mut solve.average[span];
            let scale = if matches!(codec, Codec::NodeU16) {
                f64::from((maximum(source) / f64::from(u16::MAX)) as f32)
            } else {
                0.0
            };
            payload_bytes += codec.payload_bytes(rows, actions);
            zero_bitmap_bytes += codec.zero_bitmap_bytes(rows);
            for (row, out) in source
                .chunks_exact(actions)
                .zip(target.chunks_exact_mut(actions))
            {
                codec.decode_row(row, out, scale);
                let sum = row.iter().sum::<f64>();
                if sum == 0.0 {
                    continue;
                }
                let decoded = out.iter().sum::<f64>();
                if decoded == 0.0 {
                    zeroed_positive_rows += 1;
                }
                let mut error = 0.0;
                for (&source, &weight) in row.iter().zip(out.iter()) {
                    let probability = if decoded == 0.0 {
                        1.0 / actions as f64
                    } else {
                        weight / decoded
                    };
                    zeroed_positive_actions += u64::from(source > 0.0 && probability == 0.0);
                    error += (source / sum - probability).abs();
                }
                max_row_error = max_row_error.max(error);
            }
        }

        let snapshot = solve.check().expect("evaluate the complete decoded policy");
        let delta_bb = snapshot.quality.nash_conv_bb - baseline.quality.nash_conv_bb;
        results.push(json!({
            "codec": codec.name(),
            "projectedDenseAverageBytes": payload_bytes + zero_bitmap_bytes,
            "zeroRowBitmapBytes": zero_bitmap_bytes,
            "zeroedPositiveRows": zeroed_positive_rows,
            "zeroedPositiveActions": zeroed_positive_actions,
            "maxRowL1": max_row_error,
            "strategyKey": snapshot.strategy_key,
            "deltaNashConvBb": delta_bb,
            "deltaNashConvPotFraction": delta_bb / baseline.quality.starting_pot_bb,
            "quality": snapshot.quality,
        }));
    }

    let report = json!({
        "schema": "postflop-average-codec-v1",
        "fixture": "dcfr-wide-2026-12-19/128",
        "sourceSnapshot": baseline,
        "sourceDenseAverageBytes": original.len() * size_of::<f64>(),
        "results": results,
    });
    println!("{}", serde_json::to_string_pretty(&report).unwrap());
}
