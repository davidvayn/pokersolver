//! Frozen f64 row validation and canonical little-endian policy identities.
use super::{tree::Node, RiverSolve};
use crate::{invalid, rules::Phase, CoreError};
use sha2::{Digest, Sha256};

const CHUNK_NODES: usize = 4096;
const BYTE_BUFFER: usize = 8192;
const CHUNK_DOMAIN: &[u8] = b"postflop-policy-chunk-v1\0";
const ROOT_DOMAIN: &[u8] = b"postflop-policy-root-v1\0";

pub(super) fn append(hash: &mut Sha256, values: &[f64], buffer: &mut [u8]) {
    assert!(buffer.len() >= 8 && buffer.len() % 8 == 0);
    for values in values.chunks(buffer.len() / 8) {
        let bytes = &mut buffer[..values.len() * 8];
        for (dest, value) in bytes.chunks_exact_mut(8).zip(values) {
            dest.copy_from_slice(&value.to_le_bytes());
        }
        hash.update(bytes);
    }
}

pub(super) fn parallel_scratch_bytes(nodes: u64, row_cells: u64, lanes: usize) -> Option<u64> {
    let chunks = nodes.div_ceil(CHUNK_NODES as u64);
    let lanes = (lanes.max(1) as u64).min(chunks);
    // Bounded lane-local normalization and serialization, one small receipt
    // per logical chunk, and room for the per-lane result containers.
    let per_lane = row_cells
        .checked_mul(8)?
        .checked_add(BYTE_BUFFER as u64 + 256)?;
    lanes
        .checked_mul(per_lane)?
        .checked_add(chunks.checked_mul(64)?)
}

struct ChunkReceipt {
    residual: f64,
    digest: Option<[u8; 32]>,
}

pub(super) fn verify_parallel(
    nodes: &[Node],
    average: &[f64],
    seat_widths: [usize; 2],
    policy_capacity: usize,
    lanes: usize,
    identity: Option<&mut Sha256>,
) -> Result<f64, CoreError> {
    verify_chunks(
        nodes,
        average,
        seat_widths,
        policy_capacity,
        lanes,
        identity,
        CHUNK_NODES,
    )
}

fn verify_chunks(
    nodes: &[Node],
    average: &[f64],
    seat_widths: [usize; 2],
    policy_capacity: usize,
    lanes: usize,
    identity: Option<&mut Sha256>,
    chunk_nodes: usize,
) -> Result<f64, CoreError> {
    let hash = identity.is_some();
    let chunks = nodes.len().div_ceil(chunk_nodes);
    let lanes = lanes.max(1).min(chunks);
    #[cfg(not(feature = "parallel"))]
    let lanes = lanes.min(1);
    let run_lane = |lane: usize| -> Result<Vec<ChunkReceipt>, CoreError> {
        let mut policy = vec![0.0; policy_capacity];
        let mut bytes = if hash {
            vec![0; BYTE_BUFFER]
        } else {
            Vec::new()
        };
        let mut receipts = Vec::with_capacity((chunks - lane).div_ceil(lanes));
        for chunk in (lane..chunks).step_by(lanes) {
            let start = chunk * chunk_nodes;
            let end = (start + chunk_nodes).min(nodes.len());
            let mut digest = hash.then(Sha256::new);
            if let Some(digest) = &mut digest {
                digest.update(CHUNK_DOMAIN);
                let end_cell = nodes.get(end).map_or(average.len(), |n| n.offset);
                for boundary in [start, end, nodes[start].offset, end_cell] {
                    digest.update((boundary as u64).to_le_bytes());
                }
            }
            let mut residual = 0.0f64;
            for n in &nodes[start..end] {
                if n.state.phase != Phase::Decision {
                    continue;
                }
                let actions = n.actions.len();
                let length = actions * seat_widths[n.state.to_act.unwrap() as usize];
                let policy = &mut policy[..length];
                RiverSolve::normalize(&average[n.offset..n.offset + length], policy, actions);
                for row in policy.chunks(actions) {
                    if row.iter().any(|p| !p.is_finite() || *p < 0.0 || *p > 1.0) {
                        return Err(invalid("numerics", "invalid frozen probability"));
                    }
                    residual = residual.max((row.iter().sum::<f64>() - 1.0).abs());
                }
                if let Some(digest) = &mut digest {
                    append(digest, policy, &mut bytes);
                }
            }
            receipts.push(ChunkReceipt {
                residual,
                digest: digest.map(|digest| digest.finalize().into()),
            });
        }
        Ok(receipts)
    };
    #[cfg(feature = "parallel")]
    let receipts = {
        use rayon::prelude::*;
        if lanes > 1 {
            (0..lanes)
                .into_par_iter()
                .map(run_lane)
                .collect::<Vec<_>>()
                .into_iter()
                .collect::<Result<Vec<_>, _>>()?
        } else {
            (0..lanes).map(run_lane).collect::<Result<Vec<_>, _>>()?
        }
    };
    #[cfg(not(feature = "parallel"))]
    let receipts = (0..lanes).map(run_lane).collect::<Result<Vec<_>, _>>()?;

    let mut identity = identity;
    if let Some(identity) = &mut identity {
        identity.update(ROOT_DOMAIN);
        for size in [nodes.len(), average.len(), chunk_nodes, chunks] {
            identity.update((size as u64).to_le_bytes());
        }
    }
    let mut residual = 0.0f64;
    for chunk in 0..chunks {
        // Lane striping is an execution detail. The identity streams exactly
        // one digest for each logical chunk in canonical public-node order.
        let receipt = &receipts[chunk % lanes][chunk / lanes];
        residual = residual.max(receipt.residual);
        if let Some(identity) = &mut identity {
            identity.update(receipt.digest.expect("hashed chunk"));
        }
    }
    Ok(residual)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fixture() -> RiverSolve {
        let data: serde_json::Value =
            serde_json::from_str(include_str!("../../../data/postflop/reference-v1.json")).unwrap();
        let game = serde_json::from_value(data["fixtures"][2]["game"].clone()).unwrap();
        RiverSolve::new(game, super::super::SolveOptions::default()).unwrap()
    }

    #[test]
    fn chunk_order_and_residual_are_independent_of_lanes() {
        let solve = fixture();
        let widths = solve.game.spec.ranges.each_ref().map(Vec::len);
        let capacity = solve
            .scratch
            .iter()
            .map(|frame| frame.policy.len())
            .max()
            .unwrap();
        let mut average: Vec<_> = (0..solve.average.len())
            .map(|i| (i % 17 + 1) as f64)
            .collect();
        let hash = |average: &[f64], lanes, chunk_nodes| {
            let mut identity = Sha256::new();
            let residual = verify_chunks(
                &solve.nodes,
                average,
                widths,
                capacity,
                lanes,
                Some(&mut identity),
                chunk_nodes,
            )
            .unwrap();
            (identity.finalize(), residual)
        };
        let baseline = hash(&average, 1, 2);
        for lanes in [0, 2, 4, 10] {
            assert_eq!(hash(&average, lanes, 2), baseline);
        }
        let paused = verify_chunks(&solve.nodes, &average, widths, capacity, 4, None, 2).unwrap();
        assert_eq!(paused.to_bits(), baseline.1.to_bits());
        let other_partition = hash(&average, 4, 1);
        assert_ne!(other_partition.0, baseline.0);
        assert_eq!(other_partition.1.to_bits(), baseline.1.to_bits());
        let multi_action = solve.nodes.iter().find(|n| n.actions.len() > 1).unwrap();
        average[multi_action.offset] += 123.0;
        assert_ne!(hash(&average, 4, 2).0, baseline.0);
    }

    #[test]
    fn failed_checkpoint_still_rejects_invalid_frozen_probability() {
        let solve = fixture();
        let mut average = solve.average.clone();
        average[0] = f64::INFINITY;
        let err = verify_chunks(
            &solve.nodes,
            &average,
            solve.game.spec.ranges.each_ref().map(Vec::len),
            solve
                .scratch
                .iter()
                .map(|frame| frame.policy.len())
                .max()
                .unwrap(),
            4,
            None,
            2,
        )
        .unwrap_err();
        assert_eq!(err.code, "numerics");
    }

    #[test]
    fn blocked_hashing_preserves_every_bit_and_node_boundary() {
        let values: Vec<_> = (0..4097)
            .map(|i| f64::from_bits(i * 0x1000_0001))
            .chain([
                0.0,
                -0.0,
                f64::INFINITY,
                f64::from_bits(0x7ff8_0000_0000_0001),
            ])
            .collect();
        let mut expected = Sha256::new();
        expected.update(b"same-game-algorithm-iterations");
        for value in &values {
            expected.update(value.to_le_bytes());
        }
        let expected = expected.finalize();
        for block in [8, 64, 136, 8192] {
            for node in [1, 31, 4097] {
                let mut actual = Sha256::new();
                actual.update(b"same-game-algorithm-iterations");
                let mut buffer = vec![0; block];
                for values in values.chunks(node) {
                    append(&mut actual, values, &mut buffer);
                }
                assert_eq!(actual.finalize(), expected);
            }
        }
    }
}
