//! Frozen f64 row validation and canonical little-endian policy identities.
use super::{compact, tree::Node, RiverSolve};
use crate::{invalid, rules::Phase, CoreError};
use sha2::{Digest, Sha256};

const CHUNK_NODES: usize = 4096;
const BYTE_BUFFER: usize = 8192;
const CHUNK_DOMAIN: &[u8] = b"postflop-policy-chunk-v1\0";
const ROOT_DOMAIN: &[u8] = b"postflop-policy-root-v1\0";
const PACKED_CHUNK_DOMAIN: &[u8] = b"postflop-packed-policy-chunk-v1\0";
const PACKED_ROOT_DOMAIN: &[u8] = b"postflop-packed-policy-root-v1\0";

#[derive(Clone, Copy)]
pub(super) enum Averages<'a> {
    Dense(&'a [f64]),
    Compact(&'a [u16], &'a [[f64; 2]]),
}

impl Averages<'_> {
    pub(super) fn len(self) -> usize {
        match self {
            Self::Dense(values) => values.len(),
            Self::Compact(values, _) => values.len(),
        }
    }

    #[inline]
    pub(super) fn policy(self, id: usize, node: &Node, dst: &mut [f64]) {
        let cells = node.offset..node.offset + dst.len();
        let actions = node.actions.len();
        match self {
            Self::Dense(values) => RiverSolve::normalize(&values[cells], dst, actions),
            Self::Compact(values, scales) => {
                compact::policy(&values[cells], scales[id][1], dst, actions);
            }
        }
    }
}

pub(super) fn append(hash: &mut Sha256, values: &[f64], buffer: &mut [u8]) {
    append_words(hash, values, buffer, f64::to_le_bytes);
}

fn append_words<T: Copy, const WIDTH: usize>(
    hash: &mut Sha256,
    words: &[T],
    buffer: &mut [u8],
    to_le_bytes: impl Fn(T) -> [u8; WIDTH],
) {
    assert!(buffer.len() >= WIDTH && buffer.len() % WIDTH == 0);
    for words in words.chunks(buffer.len() / WIDTH) {
        let bytes = &mut buffer[..words.len() * WIDTH];
        for (dest, &word) in bytes.as_chunks_mut::<WIDTH>().0.iter_mut().zip(words) {
            *dest = to_le_bytes(word);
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

#[derive(Clone, Copy)]
enum HashFormat<'a> {
    Normalized,
    Packed {
        codes: &'a [u16],
        scales: &'a [[f64; 2]],
    },
}

pub(super) fn verify_parallel(
    nodes: &[Node],
    average: Averages<'_>,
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
        HashFormat::Normalized,
    )
}

pub(super) fn verify_parallel_packed(
    nodes: &[Node],
    average: Averages<'_>,
    seat_widths: [usize; 2],
    policy_capacity: usize,
    lanes: usize,
    identity: Option<&mut Sha256>,
) -> Result<f64, CoreError> {
    let Averages::Compact(codes, scales) = average else {
        return Err(invalid(
            "numerics",
            "packed strategy identity requires compact averages",
        ));
    };
    verify_chunks(
        nodes,
        average,
        seat_widths,
        policy_capacity,
        lanes,
        identity,
        CHUNK_NODES,
        HashFormat::Packed { codes, scales },
    )
}

fn verify_chunks(
    nodes: &[Node],
    average: Averages<'_>,
    seat_widths: [usize; 2],
    policy_capacity: usize,
    lanes: usize,
    identity: Option<&mut Sha256>,
    chunk_nodes: usize,
    format: HashFormat<'_>,
) -> Result<f64, CoreError> {
    let hash = identity.is_some();
    let (chunk_domain, root_domain) = match format {
        HashFormat::Normalized => (CHUNK_DOMAIN, ROOT_DOMAIN),
        HashFormat::Packed { .. } => (PACKED_CHUNK_DOMAIN, PACKED_ROOT_DOMAIN),
    };
    let chunks = nodes.len().div_ceil(chunk_nodes);
    let lanes = lanes.max(1).min(chunks);
    #[cfg(not(feature = "parallel"))]
    let _ = lanes;
    let mut receipts: Vec<_> = (0..chunks)
        .map(|_| ChunkReceipt {
            residual: 0.0,
            digest: None,
        })
        .collect();
    let pending = std::sync::Mutex::new(receipts.iter_mut().enumerate());
    let run_lane = |_: usize| -> Result<(), CoreError> {
        let mut policy = vec![0.0; policy_capacity];
        let mut bytes = if hash {
            vec![0; BYTE_BUFFER]
        } else {
            Vec::new()
        };
        loop {
            let next = pending.lock().unwrap().next();
            let Some((chunk, receipt)) = next else { break };
            let start = chunk * chunk_nodes;
            let end = (start + chunk_nodes).min(nodes.len());
            let mut digest = hash.then(Sha256::new);
            if let Some(digest) = &mut digest {
                digest.update(chunk_domain);
                let end_cell = nodes.get(end).map_or(average.len(), |n| n.offset);
                for boundary in [start, end, nodes[start].offset, end_cell] {
                    digest.update((boundary as u64).to_le_bytes());
                }
            }
            let mut residual = 0.0f64;
            for (id, n) in (start..end).zip(&nodes[start..end]) {
                if n.state.phase != Phase::Decision {
                    continue;
                }
                let actions = n.actions.len();
                let length = actions * seat_widths[n.state.to_act.unwrap() as usize];
                let policy = &mut policy[..length];
                average.policy(id, n, policy);
                for row in policy.chunks(actions) {
                    if row.iter().any(|p| !p.is_finite() || *p < 0.0 || *p > 1.0) {
                        return Err(invalid("numerics", "invalid frozen probability"));
                    }
                    residual = residual.max((row.iter().sum::<f64>() - 1.0).abs());
                }
                if let Some(digest) = &mut digest {
                    match format {
                        HashFormat::Normalized => append(digest, policy, &mut bytes),
                        HashFormat::Packed { codes, scales } => {
                            // The decoder uses squared codes independently of
                            // scale magnitude. A zero scale makes the entire
                            // node uniform and ignores any old codes.
                            let scaled = scales[id][1] != 0.0;
                            digest.update([u8::from(scaled)]);
                            if scaled {
                                let cells = n.offset..n.offset + length;
                                append_words(digest, &codes[cells], &mut bytes, u16::to_le_bytes);
                            }
                        }
                    }
                }
            }
            *receipt = ChunkReceipt {
                residual,
                digest: digest.map(|digest| digest.finalize().into()),
            };
        }
        Ok(())
    };
    #[cfg(feature = "parallel")]
    if lanes > 1 {
        use rayon::prelude::*;
        (0..lanes).into_par_iter().try_for_each(run_lane)?;
    } else {
        run_lane(0)?;
    }
    #[cfg(not(feature = "parallel"))]
    run_lane(0)?;
    drop(pending);

    let mut identity = identity;
    if let Some(identity) = &mut identity {
        identity.update(root_domain);
        for size in [nodes.len(), average.len(), chunk_nodes, chunks] {
            identity.update((size as u64).to_le_bytes());
        }
    }
    let mut residual = 0.0f64;
    for receipt in receipts {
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
        let hash = |average: Averages<'_>, lanes, chunk_nodes| {
            let mut identity = Sha256::new();
            let residual = verify_chunks(
                &solve.nodes,
                average,
                widths,
                capacity,
                lanes,
                Some(&mut identity),
                chunk_nodes,
                HashFormat::Normalized,
            )
            .unwrap();
            (identity.finalize(), residual)
        };
        let baseline = hash(Averages::Dense(&average), 1, 2);
        for lanes in [0, 2, 4, 10] {
            assert_eq!(hash(Averages::Dense(&average), lanes, 2), baseline);
        }
        let count = average.len();
        let mut packed = vec![0; count];
        let mut dense = vec![0.0; count];
        let scales = vec![[1.0; 2]; solve.nodes.len()];
        let multi_action = solve.nodes.iter().rfind(|n| n.actions.len() > 1).unwrap();
        packed[multi_action.offset] = u16::MAX;
        dense[multi_action.offset] = f64::from(u16::MAX);
        assert_eq!(
            hash(Averages::Compact(&packed, &scales), 4, 2),
            hash(Averages::Dense(&dense), 1, 2)
        );
        let paused = verify_chunks(
            &solve.nodes,
            Averages::Dense(&average),
            widths,
            capacity,
            4,
            None,
            2,
            HashFormat::Normalized,
        )
        .unwrap();
        assert_eq!(paused.to_bits(), baseline.1.to_bits());
        let other_partition = hash(Averages::Dense(&average), 4, 1);
        assert_ne!(other_partition.0, baseline.0);
        assert_eq!(other_partition.1.to_bits(), baseline.1.to_bits());
        average[multi_action.offset] += 123.0;
        assert_ne!(hash(Averages::Dense(&average), 4, 2).0, baseline.0);
    }

    #[test]
    fn failed_checkpoint_still_rejects_invalid_frozen_probability() {
        let solve = fixture();
        let mut average = solve.average.clone();
        average[0] = f64::INFINITY;
        let err = verify_chunks(
            &solve.nodes,
            Averages::Dense(&average),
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
            HashFormat::Normalized,
        )
        .unwrap_err();
        assert_eq!(err.code, "numerics");
    }

    #[test]
    fn packed_identity_preserves_the_f64_residual_and_representation() {
        let solve = fixture();
        let nodes = &solve.nodes;
        let widths = solve.game.spec.ranges.each_ref().map(Vec::len);
        let capacity = solve
            .scratch
            .iter()
            .map(|frame| frame.policy.len())
            .max()
            .unwrap();
        let mut codes = vec![0; solve.averages().len()];
        let mut scales = vec![[0.0; 2]; nodes.len()];
        let (id, node) = nodes
            .iter()
            .enumerate()
            .rfind(|(_, node)| node.actions.len() > 1)
            .unwrap();
        codes[node.offset] = u16::MAX;
        codes[node.offset + 1] = u16::MAX / 2;

        let check = |codes: &[u16], scales: &[[f64; 2]], lanes, packed: bool, hash: bool| {
            let average = Averages::Compact(codes, scales);
            let format = if packed {
                HashFormat::Packed { codes, scales }
            } else {
                HashFormat::Normalized
            };
            let mut identity = Sha256::new();
            let residual = verify_chunks(
                nodes,
                average,
                widths,
                capacity,
                lanes,
                hash.then_some(&mut identity),
                2,
                format,
            )
            .unwrap();
            (identity.finalize(), residual.to_bits())
        };
        let uniform = check(&codes, &scales, 1, true, true);
        codes[node.offset + 1] = u16::MAX / 3;
        scales[id][1] = -0.0;
        assert_eq!(check(&codes, &scales, 4, true, true), uniform);

        scales[id][1] = 1.0;
        let baseline = check(&codes, &scales, 1, true, true);
        assert_ne!(baseline.0, uniform.0);
        for lanes in [0, 2, 4, 10] {
            assert_eq!(check(&codes, &scales, lanes, true, true), baseline);
        }
        let normalized = check(&codes, &scales, 1, false, true);
        assert_ne!(baseline.0, normalized.0);
        assert_eq!(baseline.1, normalized.1);
        assert_eq!(baseline.1, check(&codes, &scales, 4, true, false).1);

        scales[id][1] = f64::from_bits(1);
        assert_eq!(check(&codes, &scales, 4, true, true), baseline);
        codes[node.offset] /= 2;
        assert_ne!(check(&codes, &scales, 4, true, true).0, baseline.0);
    }

    #[test]
    fn packed_words_hash_in_little_endian_order() {
        let codes = [0x0102u16, 0x3a01, u16::MAX, 0, 8];
        let expected = Sha256::digest([2, 1, 1, 0x3a, 0xff, 0xff, 0, 0, 8, 0]);
        for block in [2, 4, 8, 16] {
            let mut actual = Sha256::new();
            append_words(&mut actual, &codes, &mut vec![0; block], u16::to_le_bytes);
            assert_eq!(actual.finalize(), expected);
        }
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
