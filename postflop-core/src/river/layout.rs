//! Target-independent upper bound for the implemented layout, not M1's proposed
//! f32-policy/action-EV census. No allocation is authorized by an incomplete walk.
use crate::{game::ValidatedGame, invalid, memory::MemoryPlan, CoreError};

pub(super) const SUCCESSOR_CAPTURE_BYTES: usize = 512 * 1024;
const ADAPTER_ALLOWANCE_BYTES: u64 = 64 * 1024 * 1024;

pub(super) fn workers() -> usize {
    #[cfg(feature = "parallel")]
    // The coordinator runs one chunk itself; only the other lanes need pool
    // threads. A one-thread native pool explicitly selects the serial baseline.
    {
        let n = rayon::current_num_threads();
        if n >= 9 {
            10
        } else if n >= 7 {
            8
        } else if n >= 3 {
            4
        } else {
            0
        }
    }
    #[cfg(not(feature = "parallel"))]
    {
        0
    }
}
pub(super) fn peak(
    game: &ValidatedGame,
    census: &MemoryPlan,
    workers: usize,
) -> Result<u64, CoreError> {
    let projected = (|| {
        let support = game.spec.ranges.iter().map(Vec::len).sum::<usize>() as u64;
        let rows = game.spec.ranges.iter().map(Vec::len).max()? as u64;
        let (contexts, kernels) = match game.spec.board.len() {
            3 => (1 + 49 + 49 * 48, 1 + 49 + 49 * 48 / 2),
            4 => (49, 49),
            _ => (1, 1),
        };
        // Two exact-length f64 tables: regrets and averages. All root
        // private rows remain retained even when a later public card blocks them.
        let arrays = census.retained_cells.checked_mul(16)?;
        // Node storage is reserved once to the complete public-node upper bound.
        // 256/node covers an <=80-byte Node, geometric child/card capacities,
        // per-allocation allowance and bookkeeping; geometry is shared separately.
        let public = census.tree_nodes.checked_mul(256)?;
        let geometry = census.visited_histories.checked_mul(2048)?;
        // Up to 16 bytes/hand for validity, rank, ranked combo and group,
        // plus 16 for optional indexed marginal sums. Board metadata covers
        // fixed plan allowances, ordered boards, unordered kernels, maps and
        // capacity growth; neither policies nor histories are merged.
        let hands = support
            .checked_mul(32)?
            .checked_mul(kernels)?
            .checked_add(1024 * (contexts + kernels))?;
        // Training retains 2*width+3 f64 vectors/depth (child values and lazy
        // policy); qualification adds width+4. No two full pools train together.
        // The two traversals are sequential, not two simultaneous full pools.
        let scratch =
            census
                .widths
                .iter()
                .enumerate()
                .try_fold(0u64, |bytes, (depth, &width)| {
                    let children = if workers > 0 {
                        width.max(census.chance_widths[depth])
                    } else {
                        width
                    };
                    let buffers = if workers > 0 {
                        2 * width as u64 + 3 * children as u64 + 5
                    } else {
                        3 * width as u64 + 7
                    } + workers as u64 * (3 * width as u64 + 7);
                    bytes
                        .checked_add(buffers.checked_mul(rows)?.checked_mul(8)?)?
                        .checked_add(1024)
                })?;
        // The adapter allowance includes 8MiB of retained worker JSON, 32MiB
        // for view construction/serialization and message/review overlap, and
        // SUCCESSOR_CAPTURE_BYTES plus 4KiB for temporary container overlap.
        // Capture moves the row buffers out of coordinator scratch,
        // never copies them to the chance lanes, and drops the previous rows
        // before checking again. The remaining headroom covers inputs and
        // adapter overhead; this is not a bound on browser-engine RSS.
        // The support allowance includes the existing root values and one
        // uncached view's up to 19 temporary action-value vectors.
        [
            arrays,
            public,
            geometry,
            hands,
            scratch,
            support.checked_mul(4096 + workers as u64 * 16)?,
            ADAPTER_ALLOWANCE_BYTES + workers as u64 * 4 * 1024 * 1024,
        ]
        .into_iter()
        .try_fold(0u64, u64::checked_add)
    })();
    projected.filter(|_| census.complete).ok_or_else(|| invalid(
        "tree-limit", "bounded layout census incomplete or overflowing; revise the explicit tree before solving",
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        game::GameSpec,
        river::{
            kernel::Hands,
            tree::{Node, Shape},
        },
        rules::Action,
    };

    #[test]
    fn metadata_allowances_cover_native_type_sizes() {
        assert!(std::mem::size_of::<Node>() <= 80);
        assert!(std::mem::size_of::<Shape>() <= 256);
        assert!(std::mem::size_of::<Action>() <= 64);
        assert!(std::mem::size_of::<Hands>() <= 192);
    }

    #[test]
    fn retained_row_bound_covers_the_real_complete_tree() {
        let data: serde_json::Value =
            serde_json::from_str(include_str!("../../../data/postflop/reference-v1.json")).unwrap();
        for fixture in data["fixtures"].as_array().unwrap() {
            let spec: GameSpec = serde_json::from_value(fixture["game"].clone()).unwrap();
            let game = spec.validate().unwrap();
            let census = crate::memory::estimate(&game);
            let (nodes, _, cells) = super::super::tree::build(
                &game,
                census.tree_nodes as usize,
                super::super::TrainingSchedule::Classic,
            )
            .unwrap();
            assert!(cells as u64 <= census.retained_cells);
            assert!(nodes.len() as u64 <= census.tree_nodes);
            assert_eq!(nodes.capacity() as u64, census.tree_nodes);
            assert!(peak(&game, &census, 0).unwrap() > cells as u64 * 16);
        }
    }
}
