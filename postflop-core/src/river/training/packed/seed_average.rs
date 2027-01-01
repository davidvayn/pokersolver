//! Convert the seeded regret policy into one weighted average contribution.
//! Carry each seat's own realization reach through the complete public tree.
use super::{compact, mask_reach, scratch, zeros, Hands, Node, RiverSolve, ValidatedGame};
use crate::{invalid, CoreError};

pub(in crate::river) fn scratch_bytes(game: &ValidatedGame) -> u64 {
    // Depth buffers and chance lanes already belong to training. A chance
    // scope submits at most one task per lane and generates jobs on demand.
    let rows = game.spec.ranges.iter().map(Vec::len).max().unwrap() as u64;
    rows * size_of::<f64>() as u64 + 16 * 1024
}

pub(in crate::river) fn seed(
    game: &ValidatedGame,
    nodes: &[Node],
    hands: &[Hands],
    context_kernel: &[usize],
    regrets: &[i16],
    average: &mut [u16],
    scales: &mut [[f64; 2]],
    strength: f64,
    scratch: &mut [scratch::Frame],
    parallel: &mut [scratch::ParallelFrame],
) -> Result<(), CoreError> {
    if !strength.is_finite() || strength <= 0.0 {
        return Err(invalid(
            "seed-average",
            "average seed mass must be positive and finite",
        ));
    }
    let widths = game.spec.ranges.each_ref().map(Vec::len);
    // Regular DCFR starts each own holding at unit reach. The private prior
    // belongs to counterfactual opponent reach, which does not enter averaging.
    let mut root_mass = zeros(widths.into_iter().max().unwrap())?;
    root_mass.fill(strength);
    Walk {
        nodes,
        hands,
        context_kernel,
    }
    .visit(
        0,
        nodes.len(),
        widths.map(|width| &root_mass[..width]),
        Tables {
            regrets,
            average,
            scales,
        },
        scratch,
        parallel,
    );
    Ok(())
}

struct Tables<'a> {
    regrets: &'a [i16],
    average: &'a mut [u16],
    scales: &'a mut [[f64; 2]],
}

impl<'a> Tables<'a> {
    fn take(&mut self, cells: usize, nodes: usize) -> Self {
        let (regrets, rest) = self.regrets.split_at(cells);
        self.regrets = rest;
        let (average, rest) = std::mem::take(&mut self.average).split_at_mut(cells);
        self.average = rest;
        let (scales, rest) = std::mem::take(&mut self.scales).split_at_mut(nodes);
        self.scales = rest;
        Self {
            regrets,
            average,
            scales,
        }
    }
}

type Reaches<'a> = [&'a [f64]; 2];

struct Walk<'a> {
    nodes: &'a [Node],
    hands: &'a [Hands],
    context_kernel: &'a [usize],
}

impl Walk<'_> {
    fn visit(
        &self,
        id: usize,
        end: usize,
        reach: Reaches<'_>,
        mut tables: Tables<'_>,
        scratch: &mut [scratch::Frame],
        parallel: &mut [scratch::ParallelFrame],
    ) {
        if tables.average.is_empty() {
            return;
        }
        let node = &self.nodes[id];
        let actor = node.state.to_act.map(usize::from);
        let actions = node.actions.len();
        let cells = actor.map_or(0, |p| actions * reach[p].len());
        let row = tables.take(cells, 1);
        let (frame, tail) = scratch.split_first_mut().unwrap();
        if let Some(p) = actor {
            let decoded = &mut frame.children[..cells];
            let masses = &mut frame.policy[..cells];
            if actions == 1 {
                masses.copy_from_slice(reach[p]);
            } else {
                compact::unpack_regret(row.regrets, row.scales[0][0], decoded);
                RiverSolve::normalize(decoded, masses, actions);
                for (masses, &weight) in masses.chunks_exact_mut(actions).zip(reach[p]) {
                    for mass in masses {
                        *mass *= weight;
                    }
                }
            }
            row.scales[0][1] = compact::pack_average(masses, row.average);
        }
        let jobs = node.children.iter().enumerate().map(move |(i, &child)| {
            let next = node.children.get(i + 1).copied().unwrap_or(end);
            let n = &self.nodes[child];
            (
                child,
                next,
                tables.take(n.end_offset - n.offset, next - child),
            )
        });
        if let Some(p) = actor {
            let child_reach = &mut frame.own[..reach[p].len()];
            for (action, (child, next, tables)) in jobs.enumerate() {
                if tables.average.is_empty() {
                    continue;
                }
                if actions == 1 {
                    self.visit(child, next, reach, tables, tail, parallel);
                } else {
                    for (out, &mass) in child_reach
                        .iter_mut()
                        .zip(frame.policy[action..cells].iter().step_by(actions))
                    {
                        *out = mass;
                    }
                    let mut next_reach = reach;
                    next_reach[p] = child_reach;
                    self.visit(child, next, next_reach, tables, tail, parallel);
                }
            }
            return;
        }
        #[cfg(feature = "parallel")]
        if !parallel.is_empty() && node.state.board.len() == 3 {
            let queue = std::sync::Mutex::new(jobs);
            let lanes = parallel.len();
            rayon::in_place_scope(|scope| {
                for (lane, worker) in parallel.iter_mut().enumerate() {
                    let queue = &queue;
                    let mut run = move || loop {
                        let job = queue.lock().unwrap().next();
                        let Some((child, next, tables)) = job else {
                            break;
                        };
                        let reaches = self.mask(child, reach, &mut worker.own, &mut worker.other);
                        self.visit(
                            child,
                            next,
                            reaches,
                            tables,
                            &mut worker.frames[self.nodes[child].depth..],
                            &mut [],
                        );
                    };
                    if lane + 1 == lanes {
                        run();
                    } else {
                        scope.spawn(move |_| run());
                    }
                }
            });
            return;
        }
        for (child, next, tables) in jobs {
            let reaches = self.mask(child, reach, &mut frame.own, &mut frame.other);
            self.visit(child, next, reaches, tables, tail, parallel);
        }
    }

    fn mask<'a>(
        &self,
        child: usize,
        reach: Reaches<'_>,
        first: &'a mut [f64],
        second: &'a mut [f64],
    ) -> Reaches<'a> {
        // The trainer applies chance probability to counterfactual opponent
        // reach. Its own reach is only masked for public-card blockers.
        let kernel = &self.hands[self.context_kernel[self.nodes[child].context]];
        let first = &mut first[..reach[0].len()];
        let second = &mut second[..reach[1].len()];
        mask_reach(reach[0], &kernel.valid[0], first);
        mask_reach(reach[1], &kernel.valid[1], second);
        [first, second]
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        cards::Combo,
        game::{ComboWeight, GameSpec},
        river::{kernel::Support, tree, TrainingSchedule},
        rules::Size,
    };
    use std::sync::Arc;

    #[test]
    fn average_uses_own_action_reach_and_masks_both_arrivals() {
        let fixtures: serde_json::Value = serde_json::from_str(include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../data/postflop/reference-v1.json"
        )))
        .unwrap();
        let mut spec: GameSpec =
            serde_json::from_value(fixtures["fixtures"][4]["game"].clone()).unwrap();
        spec.betting.max_raises = Some(0);
        spec.betting.include_all_in = false;
        for (street_index, street) in spec.betting.streets.iter_mut().enumerate() {
            street.bets = if street_index == 1 {
                [vec![], vec![]]
            } else {
                std::array::from_fn(|_| vec![Size::Pot { basis_points: 5000 }])
            };
            street.raises = [vec![], vec![]];
        }
        spec.ranges = [[[45, 46], [48, 49]], [[40, 41], [42, 43]]].map(|range| {
            range
                .into_iter()
                .enumerate()
                .map(|(i, [a, b])| ComboWeight {
                    combo_key: Combo::new(a, b).key() as u16,
                    weight: [1.0, 3.0][i],
                })
                .collect()
        });
        let game = spec.validate().unwrap();
        let (nodes, boards, cells) =
            tree::build(&game, 100_000, TrainingSchedule::Classic).unwrap();
        let support = Arc::new(Support::new(&game));
        let hands: Vec<_> = boards
            .iter()
            .map(|board| Hands::new(support.clone(), board))
            .collect();
        let context_kernel: Vec<_> = (0..boards.len()).collect();
        let flop_ip = nodes[0].children[0];
        let turn_chance = nodes[flop_ip].children[0];
        let arrive = |chance: usize, card| {
            let node = &nodes[chance];
            node.children[node.cards.iter().position(|&c| c == card).unwrap()]
        };
        let turn_oop = arrive(turn_chance, 11);
        let turn_ip = nodes[turn_oop].children[0];
        let river_chance = nodes[turn_ip].children[0];
        let river_oop = arrive(river_chance, 42);
        let river_ip = nodes[river_oop].children[0];
        let mut regrets = vec![1; cells];
        regrets[..4].copy_from_slice(&[1, 3, 3, 1]);
        let ip_offset = nodes[flop_ip].offset;
        regrets[ip_offset..ip_offset + 4].copy_from_slice(&[0, 4, -4, -1]);
        let run = |parallel: &mut [scratch::ParallelFrame]| {
            let mut average = vec![0; cells];
            let mut scales = vec![[32767.0, 0.0]; nodes.len()];
            seed(
                &game,
                &nodes,
                &hands,
                &context_kernel,
                &regrets,
                &mut average,
                &mut scales,
                2.0,
                &mut scratch::frames(&nodes, 2, false),
                parallel,
            )
            .unwrap();
            (average, scales)
        };
        let (average, scales) = run(&mut []);
        let assert_masses = |id: usize, expected: &[f64]| {
            let offset = nodes[id].offset;
            let mut actual = vec![0.0; expected.len()];
            compact::unpack_average(
                &average[offset..offset + expected.len()],
                scales[id][1],
                &mut actual,
            );
            for (value, expected) in actual.into_iter().zip(expected) {
                if *expected == 0.0 {
                    assert_eq!(value, 0.0, "node {id}");
                } else {
                    assert!(
                        (value - expected).abs() < 5e-5,
                        "node {id}: {value} vs {expected}"
                    );
                }
            }
        };
        assert_masses(0, &[0.5, 1.5, 1.5, 0.5]);
        assert_masses(flop_ip, &[0.0, 2.0, 1.0, 1.0]);
        assert_masses(turn_oop, &[0.5, 1.5]);
        assert_masses(turn_ip, &[0.0, 1.0]);
        assert_masses(arrive(turn_chance, 45), &[0.0, 1.5]);
        assert_masses(river_oop, &[0.25, 0.25, 0.75, 0.75]);
        assert_masses(river_ip, &[0.0; 4]);
        assert!(scales.iter().all(|scale| scale[0] == 32767.0));

        #[cfg(all(feature = "parallel", not(target_arch = "wasm32")))]
        {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(2)
                .build()
                .unwrap();
            let with_lanes = pool.install(|| run(&mut scratch::parallel_frames(&nodes, 2, 2)));
            assert_eq!(with_lanes, (average, scales));
        }
    }
}
