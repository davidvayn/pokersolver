//! Isolate the cost of revisiting compiled boards. Setup is outside the timer.
use super::*;
use std::{hint::black_box, time::Instant};

pub(super) fn support(width: usize, other: usize) -> Arc<Support> {
    let fixtures: serde_json::Value =
        serde_json::from_str(include_str!("../../../../data/postflop/reference-v1.json")).unwrap();
    let mut spec: crate::GameSpec =
        serde_json::from_value(fixtures["fixtures"][0]["game"].clone()).unwrap();
    spec.board = vec![48, 37, 22];
    let all = all_combos();
    spec.ranges = std::array::from_fn(|p| {
        (0..all.len())
            .map(|i| (i * 503 + p * 271) % all.len())
            .filter(|&i| all[i].cards().iter().all(|c| !spec.board.contains(c)))
            .take([width, other][p])
            .map(|i| crate::game::ComboWeight {
                combo_key: i as u16,
                weight: 1.0,
            })
            .collect()
    });
    let mut support = Support::new(&spec.validate().unwrap());
    if width.max(other) <= indexed::MAX_HANDS {
        support.extra_index_bytes_per_hand =
            super::super::runout::extra_index_bytes([width, other]);
    }
    Arc::new(support)
}

#[test]
#[ignore = "manual release timing, no latency assertion"]
fn terminal_throughput() {
    for n in [32, 64, 128, 512, 1176] {
        let support = support(n, n);
        let deck: Vec<_> = (0..52).filter(|c| ![48, 37, 22].contains(c)).collect();
        let boards: Vec<_> = (0..128)
            .map(|k| {
                let i = k % 49;
                Hands::new(
                    support.clone(),
                    &[48, 37, 22, deck[i], deck[(i + 1 + k / 49) % 49]],
                )
            })
            .collect();
        let mut out = vec![0.; n];
        let mut scratch = out.clone();
        for (label, showdown, stride) in [
            ("fold", false, 1),
            ("dense", true, 1),
            ("sparse", true, 8),
            ("single", true, n),
        ] {
            let reaches: Vec<Vec<f64>> = (0..2 * boards.len())
                .map(|k| {
                    let valid = &boards[k / 2].valid[1 - k % 2];
                    let mut reach = vec![0.; n];
                    for (j, w) in reach.iter_mut().enumerate() {
                        if valid[j] && (j + 37 * k) % stride == 0 {
                            *w = ((j * 19 + 13 * k) % 97 + 1) as f64 / 103.0;
                        }
                    }
                    if reach.iter().all(|&w| w == 0.0) {
                        let j = (0..n)
                            .map(|i| (37 * k + i) % n)
                            .find(|&i| valid[i])
                            .unwrap();
                        reach[j] = 0.5;
                    }
                    reach
                })
                .collect();
            let count = 4_194_304 / n;
            let mut samples = Vec::new();
            for _ in 0..7 {
                let start = Instant::now();
                for k in 0..count {
                    let hands = &boards[k / 2 % boards.len()];
                    hands.values_into(
                        k % 2,
                        black_box(&reaches[k % reaches.len()]),
                        black_box([-3., 1., 5.]),
                        showdown,
                        &mut out,
                        &mut scratch,
                    );
                    black_box((&out, &scratch));
                }
                samples.push(start.elapsed().as_nanos() as f64 / count as f64);
            }
            samples.sort_by(f64::total_cmp);
            println!("{n} {label} {:.2} ns/call", samples[3]);
        }
    }
}
