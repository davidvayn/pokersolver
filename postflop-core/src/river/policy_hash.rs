//! Canonical little-endian policy bytes, fed to SHA in blocks rather than one
//! eight-byte call per probability. No precision, byte order or identity change.
use sha2::{Digest, Sha256};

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

#[cfg(test)]
mod tests {
    use super::*;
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
