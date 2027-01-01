//! Warm starts for flop training. Positive regret priors change the first
//! strategies. Compact training owns the separate average-policy tables.
//! The frozen strategy is still evaluated against the entire legal tree.
use super::{compact::pack_regret, Hands, Node, ValidatedGame};

pub(super) mod conditional_seed;
pub(super) mod conditioned;
mod context;
pub(super) mod learned;
#[cfg(all(feature = "fit-policy", not(target_arch = "wasm32")))]
pub(crate) mod teacher;

// Three f64 vectors per seat and unordered board, Vec headers, the
// board list and allocator headroom. Priors and one sort buffer are
// separate. A flop has at most 49 turns and 49 * 48 / 2 river kernels.
pub(super) fn scratch_bytes(game: &ValidatedGame) -> u64 {
    let hands = game.spec.ranges.iter().map(Vec::len).sum::<usize>() as u64;
    (1 + 49 + 49 * 48 / 2) * (24 * hands + 512) + 32 * hands
}

pub(super) fn compact_scratch_bytes(game: &ValidatedGame, row_cells: u64, workers: usize) -> u64 {
    // Each lane packs one node at a time, with one reusable f64 buffer.
    scratch_bytes(game) + workers.max(1) as u64 * (row_cells * 8 + 256)
}

struct Strength {
    equity: Vec<f64>,
    mass: Vec<f64>,
    percentile: Vec<f64>,
    prior_equity: f64,
    prior_joint_mass: f64,
}

impl Strength {
    fn new(width: usize) -> Self {
        Self {
            equity: vec![0.0; width],
            mass: vec![0.0; width],
            percentile: vec![0.0; width],
            prior_equity: 0.0,
            prior_joint_mass: 0.0,
        }
    }

    fn add(&mut self, river: &Self) {
        for (sum, value) in self.equity.iter_mut().zip(&river.equity) {
            *sum += value;
        }
        for (sum, value) in self.mass.iter_mut().zip(&river.mass) {
            *sum += value;
        }
    }

    fn finish(&mut self, weights: &[f64], order: &mut [usize]) {
        let total: f64 = self.mass.iter().zip(weights).map(|(m, w)| m * w).sum();
        if total == 0.0 {
            return;
        }
        let mut weighted_equity = 0.0;
        for ((value, &mass), &weight) in self.equity.iter_mut().zip(&self.mass).zip(weights) {
            if mass > 0.0 {
                weighted_equity += *value * weight;
                *value /= mass;
            }
        }
        self.prior_equity = weighted_equity / total;
        self.prior_joint_mass = total;
        // Sum tied hands in canonical order, even across different sort implementations.
        order.sort_unstable_by(|&l, &r| self.equity[l].total_cmp(&self.equity[r]).then(l.cmp(&r)));
        let mut cumulative = 0.0;
        let mut start = 0;
        while start < order.len() {
            let mut end = start + 1;
            while end < order.len() && self.equity[order[start]] == self.equity[order[end]] {
                end += 1;
            }
            let group = &order[start..end];
            let weight: f64 = group.iter().map(|&i| self.mass[i] * weights[i]).sum();
            for &i in group {
                self.percentile[i] = (cumulative + weight / 2.0) / total;
            }
            cumulative += weight;
            start = end;
        }
    }
}

// Compute equity against the unconditioned opposing range. The showdown
// kernel supplies the sum of wins plus half of ties, and compatible mass.
// A river board contributes once to the flop and once to each possible
// turn. Divide only after summing, to respect blockers on each runout.
fn strengths(
    boards: &[Vec<u8>],
    hands: &[Hands],
    context_kernel: &[usize],
    priors: &[Vec<f64>; 2],
) -> Vec<[Strength; 2]> {
    let root = context_kernel[0];
    let mut turns = [root; 52];
    let mut rivers = vec![None; hands.len()];
    for (board, &id) in boards.iter().zip(context_kernel) {
        match board.as_slice() {
            [_, _, _, turn] => turns[*turn as usize] = id,
            [_, _, _, a, b] => rivers[id] = Some([*a, *b]),
            _ => {}
        }
    }
    let mut values: Vec<[Strength; 2]> = (0..hands.len())
        .map(|_| std::array::from_fn(|p| Strength::new(priors[p].len())))
        .collect();
    let sample = |(id, pair): (usize, &mut [Strength; 2])| {
        if rivers[id].is_some() {
            for (p, v) in pair.iter_mut().enumerate() {
                hands[id].values_into(
                    p,
                    &priors[1 - p],
                    [0.0, 0.5, 1.0],
                    true,
                    &mut v.equity,
                    &mut v.mass,
                );
            }
        }
    };
    #[cfg(feature = "parallel")]
    {
        use rayon::prelude::*;
        values.par_iter_mut().enumerate().for_each(sample);
    }
    #[cfg(not(feature = "parallel"))]
    values.iter_mut().enumerate().for_each(sample);

    // Reduce in kernel order, independently of the thread count.
    for (id, cards) in rivers.into_iter().enumerate() {
        let Some([a, b]) = cards else { continue };
        for parent in [root, turns[a as usize], turns[b as usize]] {
            let [aggregate, river] = values.get_disjoint_mut([parent, id]).unwrap();
            for (total, v) in aggregate.iter_mut().zip(river) {
                total.add(v);
            }
        }
    }
    for p in 0..2 {
        let mut order: Vec<usize> = (0..priors[p].len()).collect();
        for pair in &mut values {
            pair[p].finish(&priors[p], &mut order);
        }
    }
    values
}

fn ramp(value: f64, threshold: f64, width: f64) -> f64 {
    (0.5 + (value - threshold) / width).clamp(0.0, 1.0)
}

// Fixed heuristics for the starting policy only. Defend near the minimum
// defense frequency, favor strong hands for ordinary bets, and reserve
// large overbets for the tails of the weighted strength distribution.
fn fill_node(node: &Node, p: usize, strength: &Strength, units_per_bb: u32, regrets: &mut [f64]) {
    let pot = node.state.pot() as f64;
    let wager = node.state.street_bets[1 - p].saturating_sub(node.state.street_bets[p]) as f64;
    let defense = ((pot - wager) / pot).max(0.02);
    let position = if node.state.acted[1 - p] { 1.0 } else { 0.5 };
    // Counterfactual values include the probability of the public cards.
    let chance = [1.0, 45.0, 45.0 * 44.0][node.state.board.len() - 3];
    let scale = 0.18 * (pot / units_per_bb as f64) / chance;
    let count = node.actions.len();
    for (i, row) in regrets.chunks_exact_mut(count).enumerate() {
        if strength.mass[i] == 0.0 {
            continue;
        }
        let rank = strength.percentile[i];
        let call = ramp(rank, 1.0 - defense, 0.035_f64.max(defense * 0.55));
        let mut total = 0.0;
        for (weight, action) in row.iter_mut().zip(&node.actions) {
            *weight = match action.kind {
                "fold" => 1.0 - call,
                "call" => call,
                "check" => 1.0,
                "bet" | "raise" => {
                    let ratio = (action.target.unwrap() - node.state.street_bets[p]) as f64 / pot;
                    if ratio > 3.0 {
                        let tail = (1.0 / (1.0 + ratio)).max(0.0125);
                        let width = 0.035_f64.max(tail);
                        let value = ramp(rank, 1.0 - tail, width);
                        let bluff = ramp(1.0 - rank, 1.0 - tail, width);
                        0.23 * (value * value + 0.4 * bluff * bluff)
                    } else {
                        let value = ramp(strength.equity[i], 0.60, 0.31);
                        let bluff = ramp(1.0 - rank, 0.78, 0.28);
                        1.15 * position * (0.10 + value + 0.3 * bluff) / (1.0 + ratio)
                    }
                }
                _ => unreachable!("unknown betting action"),
            };
            total += *weight;
        }
        // A 3% uniform component keeps every legal action in play.
        for r in row {
            *r = scale * (0.97 * *r / total + 0.03 / count as f64);
        }
    }
}

fn fill_learned_node(
    node: &Node,
    p: usize,
    strength: &Strength,
    starting_pot_bb: f64,
    regrets: &mut [f64],
) {
    let street = node.state.board.len() - 3;
    // Board mass is summed over the remaining unordered runouts. Remove
    // that multiplicity, then include the probability of cards already dealt.
    let remaining_runouts = [990.0, 44.0, 1.0][street];
    let deal_divisor = [1.0, 45.0, 45.0 * 44.0][street];
    // Anchor to the starting pot so rare prior bet/call lines don't get a
    // disproportionately large regret prior just because they built the pot.
    let scale = 0.40 * starting_pot_bb / deal_divisor;
    let features = learned::NodeFeatures::new(node, p);
    for (i, row) in regrets.chunks_exact_mut(node.actions.len()).enumerate() {
        if strength.mass[i] == 0.0 {
            row.fill(0.0);
            continue;
        }
        features.predict(strength.equity[i], strength.percentile[i], row);
        // Keep a representable prior after packing even when the compatible
        // opponent weight for a live hand is much smaller than its neighbors'.
        let row_scale = scale * (strength.mass[i] / remaining_runouts).clamp(0.05, 1.0);
        for regret in row {
            *regret *= row_scale;
        }
    }
}

pub(super) fn seed(
    game: &ValidatedGame,
    nodes: &[Node],
    boards: &[Vec<u8>],
    hands: &[Hands],
    context_kernel: &[usize],
    regrets: &mut [f64],
) {
    let priors = std::array::from_fn(|p| game.spec.ranges[p].iter().map(|h| h.weight).collect());
    let strength = strengths(boards, hands, context_kernel, &priors);
    let fill = |nodes: &[Node], regrets: &mut [f64]| {
        let base = nodes[0].offset;
        for node in nodes {
            let Some(p) = node.state.to_act.map(usize::from) else {
                continue;
            };
            if node.actions.len() < 2 {
                continue;
            }
            let index = node.offset - base;
            let cells = priors[p].len() * node.actions.len();
            fill_node(
                node,
                p,
                &strength[context_kernel[node.context]][p],
                game.spec.units_per_bb,
                &mut regrets[index..index + cells],
            );
        }
    };
    // Split only at whole node boundaries. Even repeated boards retain
    // separate regret rows for every ordered action and chance history.
    #[cfg(feature = "parallel")]
    if super::layout::workers() > 0 {
        rayon::scope(|scope| {
            let mut rest = regrets;
            let mut parts = nodes.chunks(4096).peekable();
            while let Some(chunk) = parts.next() {
                let len = parts
                    .peek()
                    .map_or(rest.len(), |next| next[0].offset - chunk[0].offset);
                let (rows, tail) = rest.split_at_mut(len);
                scope.spawn(move |_| fill(chunk, rows));
                rest = tail;
            }
        });
        return;
    }
    fill(nodes, regrets);
}

pub(super) fn seed_compact(
    game: &ValidatedGame,
    nodes: &[Node],
    boards: &[Vec<u8>],
    hands: &[Hands],
    context_kernel: &[usize],
    regrets: &mut [i16],
    scales: &mut [[f64; 2]],
    learned: bool,
) {
    let priors = std::array::from_fn(|p| game.spec.ranges[p].iter().map(|h| h.weight).collect());
    let strength = strengths(boards, hands, context_kernel, &priors);
    let starting_pot_bb = nodes[0].state.pot() as f64 / f64::from(game.spec.units_per_bb);
    let cells = |node: &Node| {
        node.state
            .to_act
            .map_or(0, |p| priors[p as usize].len() * node.actions.len())
    };
    let fill = |nodes: &[Node], regrets: &mut [i16], scales: &mut [[f64; 2]]| {
        let base = nodes[0].offset;
        let mut scratch = vec![0.0; nodes.iter().map(cells).max().unwrap()];
        for (node, scale) in nodes.iter().zip(scales) {
            let Some(p) = node.state.to_act.map(usize::from) else {
                continue;
            };
            if node.actions.len() < 2 {
                continue;
            }
            let index = node.offset - base;
            let row = &mut scratch[..cells(node)];
            let strength = &strength[context_kernel[node.context]][p];
            if learned {
                fill_learned_node(node, p, strength, starting_pot_bb, row);
            } else {
                row.fill(0.0);
                fill_node(node, p, strength, game.spec.units_per_bb, row);
            }
            scale[0] = pack_regret(row, &mut regrets[index..index + row.len()]);
        }
    };

    #[cfg(feature = "parallel")]
    if super::layout::workers() > 0 {
        let chunk_nodes = nodes.len().div_ceil(super::layout::workers());
        rayon::scope(|scope| {
            let mut remaining_rows = regrets;
            let mut remaining_scales = scales;
            let mut parts = nodes.chunks(chunk_nodes).peekable();
            while let Some(chunk) = parts.next() {
                let len = parts.peek().map_or(remaining_rows.len(), |next| {
                    next[0].offset - chunk[0].offset
                });
                let (rows, row_tail) = remaining_rows.split_at_mut(len);
                let (scales, scale_tail) = remaining_scales.split_at_mut(chunk.len());
                scope.spawn(move |_| fill(chunk, rows, scales));
                remaining_rows = row_tail;
                remaining_scales = scale_tail;
            }
        });
        return;
    }
    fill(nodes, regrets, scales);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::river::{layout, RiverSolve, TrainingSchedule};

    #[test]
    fn weighted_percentiles_group_ties_and_ignore_blocked_rows() {
        let mut v = Strength {
            equity: vec![0.25, 0.125, 0.0, 0.75],
            mass: vec![1., 0.5, 0., 1.],
            percentile: vec![0.; 4],
            ..Strength::new(0)
        };
        v.finish(&[1., 2., 100., 2.], &mut [3, 1, 2, 0]);
        assert_eq!(v.equity, [0.25, 0.25, 0., 0.75]);
        assert_eq!(v.percentile, [0.25, 0.25, 0., 0.75]);
    }

    #[test]
    fn compact_seed_packs_each_node_and_leaves_average_scales_alone() {
        let fixtures: serde_json::Value =
            serde_json::from_str(include_str!("../../../data/postflop/reference-v1.json")).unwrap();
        let mut game: crate::GameSpec =
            serde_json::from_value(fixtures["fixtures"][0]["game"].clone()).unwrap();
        game.board.truncate(3);
        game.ranges[0].push(crate::game::ComboWeight {
            combo_key: crate::cards::Combo::new(12, 13).key() as u16,
            weight: 2.0,
        });
        game.betting.include_all_in = false;
        game.betting.max_raises = Some(0);
        for street in &mut game.betting.streets {
            street.bets.iter_mut().for_each(Vec::clear);
        }
        game.betting.streets[2].bets[0].push(crate::rules::Size::To { chips: 1000 });
        let request = serde_json::json!({"game":game, "trainingSchedule":"wide-flop-seeded"});
        let solve = RiverSolve::from_json(&request.to_string()).unwrap();
        let mut packed = vec![0; solve.regrets.len()];
        let mut scales = vec![[0.0, 1.0]; solve.nodes.len()];
        seed_compact(
            &solve.game,
            &solve.nodes,
            &solve.boards,
            &solve.hands,
            &solve.context_kernel,
            &mut packed,
            &mut scales,
            false,
        );

        let mut expected = vec![0; packed.len()];
        for (node, scale) in solve.nodes.iter().zip(scales) {
            assert_eq!(scale[1], 1.0);
            let Some(p) = node.state.to_act.map(usize::from) else {
                assert_eq!(scale[0], 0.0);
                continue;
            };
            if node.actions.len() < 2 {
                assert_eq!(scale[0], 0.0);
                continue;
            }
            let len = solve.game.spec.ranges[p].len() * node.actions.len();
            let range = node.offset..node.offset + len;
            assert_eq!(
                scale[0],
                pack_regret(&solve.regrets[range.clone()], &mut expected[range]),
            );
        }
        assert_eq!(packed, expected);
    }

    #[test]
    fn learned_seed_keeps_all_actions_for_supported_rows_on_each_street() {
        let fixtures: serde_json::Value =
            serde_json::from_str(include_str!("../../../data/postflop/reference-v1.json")).unwrap();
        let mut game: crate::GameSpec =
            serde_json::from_value(fixtures["fixtures"][0]["game"].clone()).unwrap();
        let combos = crate::cards::all_combos();
        let shared_card = combos[game.ranges[1][0].combo_key as usize].low;
        let [oop, ip] = &mut game.ranges;
        for (range, pair, weight) in [(oop, [12, shared_card], 2.0), (ip, [36, 37], 1e-8)] {
            range.push(crate::game::ComboWeight {
                combo_key: crate::cards::Combo::new(pair[0], pair[1]).key() as u16,
                weight,
            });
        }
        game.board.truncate(3);
        game.betting.include_all_in = false;
        game.betting.max_raises = Some(0);
        for street in &mut game.betting.streets {
            street.bets = [vec![crate::rules::Size::To { chips: 1000 }], vec![]];
        }
        let solve = RiverSolve::new(game, Default::default()).unwrap();
        let mut packed = vec![0; solve.regrets.len()];
        let mut scales = vec![[0.0, 1.0]; solve.nodes.len()];
        seed_compact(
            &solve.game,
            &solve.nodes,
            &solve.boards,
            &solve.hands,
            &solve.context_kernel,
            &mut packed,
            &mut scales,
            true,
        );

        let mut supported = [false; 3];
        let mut blocked = false;
        for (node, scale) in solve.nodes.iter().zip(scales) {
            assert_eq!(scale[1], 1.0);
            let Some(p) = node.state.to_act.map(usize::from) else {
                continue;
            };
            let count = node.actions.len();
            if count < 2 {
                continue;
            }
            let [own, opponent] = [&solve.game.spec.ranges[p], &solve.game.spec.ranges[1 - p]];
            let kernel = solve.kernel(node.context);
            for (i, hand) in own.iter().enumerate() {
                let start = node.offset + i * count;
                let row = &packed[start..start + count];
                let live = kernel.valid[p][i]
                    && opponent.iter().enumerate().any(|(j, other)| {
                        kernel.valid[1 - p][j]
                            && !combos[hand.combo_key as usize]
                                .overlaps(combos[other.combo_key as usize])
                    });
                if live {
                    supported[node.state.board.len() - 3] = true;
                    assert!(row.iter().all(|&regret| regret > 0));
                    assert!(scale[0] > 0.0 && scale[0].is_finite());
                } else {
                    blocked = true;
                    assert!(row.iter().all(|&regret| regret == 0));
                }
            }
        }
        assert_eq!(supported, [true; 3]);
        assert!(blocked);
    }

    #[test]
    fn all_in_seed_counts_both_turn_orders_and_reserves_scratch_before_allocation() {
        let fixtures: serde_json::Value =
            serde_json::from_str(include_str!("../../../data/postflop/reference-v1.json")).unwrap();
        let mut game: crate::GameSpec =
            serde_json::from_value(fixtures["fixtures"][0]["game"].clone()).unwrap();
        game.board.truncate(3);
        game.acted = [true, true];
        game.street_bets = [0, 45000];
        game.last_full_raise = 45000;
        game.stacks[1] = 0;
        let mut request =
            serde_json::json!({"game":game, "trainingSchedule":"wide-flop-batched-extended"});
        let baseline = RiverSolve::plan(&request.to_string(), layout::workers()).unwrap();
        request["trainingSchedule"] = "wide-flop-seeded".into();
        let plan = RiverSolve::plan(&request.to_string(), layout::workers()).unwrap();
        assert_eq!(baseline.game_key, plan.game_key);
        assert!(plan.estimated_peak_bytes > baseline.estimated_peak_bytes);
        request["options"] = serde_json::json!({"targetPotFraction":0.005,"memoryBudgetBytes":plan.estimated_peak_bytes-1});
        assert_eq!(
            RiverSolve::from_json(&request.to_string())
                .err()
                .unwrap()
                .code,
            "memory-budget"
        );
        request["options"]["memoryBudgetBytes"] = plan.estimated_peak_bytes.into();
        let solve = RiverSolve::from_json(&request.to_string()).unwrap();
        assert_eq!(solve.schedule, TrainingSchedule::WideFlopSeeded);
        assert_eq!(solve.iterations(), 0);
        assert!(solve.average.iter().all(|&a| a == 0.));
        assert_eq!(solve.regrets.len(), 2);
        assert!(solve.regrets.iter().all(|&r| r > 0. && r.is_finite()));
        let table = strengths(
            &solve.boards,
            &solve.hands,
            &solve.context_kernel,
            &[vec![1.], vec![1.]],
        );
        for (board, &id) in solve.boards.iter().zip(&solve.context_kernel) {
            let mass = match board.len() {
                3 => 990.,
                4 => 44.,
                5 => 1.,
                _ => unreachable!(),
            };
            assert_eq!(table[id][0].mass, [mass]);
            assert_eq!(table[id][1].mass, [mass]);
            assert!((table[id][0].equity[0] + table[id][1].equity[0] - 1.).abs() < 1e-12);
        }
    }
}
