//! Initialize packed regrets in public-history order so later predictions see
//! both weighted ranges after the earlier seeded actions.
use super::{
    context::{History, RangeStats},
    strengths, Hands, Node, Strength, ValidatedGame,
};
use crate::{
    invalid,
    river::{compact, scratch, RiverSolve},
    CoreError,
};

const REGRET_WEIGHT: f64 = 0.40;
const AVERAGE_WEIGHT: f64 = 64.0;
const OFF_POLICY_MASS: f64 = 0.30;

pub(in crate::river) fn scratch_bytes(game: &ValidatedGame) -> u64 {
    // The walk uses existing training buffers. A flop chance split submits at
    // most one task per lane and claims disjoint jobs from a lazy iterator.
    super::scratch_bytes(game) + 16 * 1024
}

pub(in crate::river) fn seed(
    game: &ValidatedGame,
    nodes: &[Node],
    boards: &[Vec<u8>],
    hands: &[Hands],
    context_kernel: &[usize],
    regrets: &mut [i16],
    average: &mut [u16],
    scales: &mut [[f64; 2]],
    scratch: &mut [scratch::Frame],
    parallel: &mut [scratch::ParallelFrame],
) -> Result<(), CoreError> {
    let weights = |seat: usize| -> Result<Vec<f64>, CoreError> {
        let range = &game.spec.ranges[seat];
        let mut prior = Vec::new();
        prior
            .try_reserve_exact(range.len())
            .map_err(|_| invalid("allocation", "unable to allocate conditioned seed priors"))?;
        prior.extend(range.iter().map(|h| h.weight));
        Ok(prior)
    };
    let priors = [weights(0)?, weights(1)?];
    let strengths = strengths(boards, hands, context_kernel, &priors);
    Walk {
        nodes,
        hands,
        context_kernel,
        strengths: &strengths,
        priors: priors.each_ref().map(Vec::as_slice),
        // Very short stacks can change the calling strategy abruptly. Keep
        // the full prior scale on counterfactual lines for those games.
        mass_floor: if game.spec.stacks.iter().min().copied().unwrap()
            <= game.spec.pot_before_street / 2
        {
            1.0
        } else {
            OFF_POLICY_MASS
        },
        pot: nodes[0].state.pot() as f64 / f64::from(game.spec.units_per_bb),
    }
    .visit(
        0,
        nodes.len(),
        priors.each_ref().map(Vec::as_slice),
        History::default(),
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
    regrets: &'a mut [i16],
    average: &'a mut [u16],
    scales: &'a mut [[f64; 2]],
}

impl<'a> Tables<'a> {
    fn take(&mut self, cells: usize, nodes: usize) -> Self {
        let (regrets, rest) = std::mem::take(&mut self.regrets).split_at_mut(cells);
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
    strengths: &'a [[Strength; 2]],
    priors: Reaches<'a>,
    mass_floor: f64,
    pot: f64,
}

impl Walk<'_> {
    fn visit(
        &self,
        id: usize,
        end: usize,
        reach: Reaches<'_>,
        history: History,
        mut tables: Tables<'_>,
        scratch: &mut [scratch::Frame],
        parallel: &mut [scratch::ParallelFrame],
    ) {
        if tables.regrets.is_empty() {
            return;
        }
        let node = &self.nodes[id];
        let (frame, tail) = scratch.split_first_mut().unwrap();
        let actor = node.state.to_act.map(usize::from);
        let actions = node.actions.len();
        let cells = actor.map_or(0, |p| actions * reach[p].len());
        let row = tables.take(cells, 1);
        let jobs = node.children.iter().enumerate().map(move |(i, &child)| {
            let next = node.children.get(i + 1).copied().unwrap_or(end);
            let n = &self.nodes[child];
            (
                i,
                child,
                next,
                tables.take(n.end_offset - n.offset, next - child),
            )
        });
        if let Some(p) = actor {
            if actions == 1 {
                row.regrets.fill(0);
                row.scales[0][0] = 0.0;
                let mass = &mut frame.children[..cells];
                for ((out, &weight), &prior) in mass.iter_mut().zip(reach[p]).zip(self.priors[p]) {
                    *out = AVERAGE_WEIGHT * (weight / prior);
                }
                row.scales[0][1] = compact::pack_average(mass, row.average);
                for (action, child, next, table) in jobs {
                    self.visit(
                        child,
                        next,
                        reach,
                        history.child(node, action),
                        table,
                        tail,
                        parallel,
                    );
                }
                return;
            }
            let staged = &mut frame.children[..cells];
            let masses = &mut frame.masses[..reach[p].len()];
            self.predict(
                node,
                p,
                reach,
                history,
                staged,
                masses,
                &mut frame.policy[..reach[p].len()],
            );
            let scale = compact::pack_regret(staged, row.regrets);
            row.scales[0][0] = scale;
            // Follow the actual packed seed. Quantization can change a small
            // action's probability before either training or averaging reads it.
            let policy = &mut frame.policy[..cells];
            compact::unpack_regret(row.regrets, scale, staged);
            RiverSolve::normalize(staged, policy, actions);
            // The ranges carry chart weights, whereas average strategies
            // carry only this player's realization probabilities. Both use
            // the same decoded policy, so avoid a second whole-tree walk.
            for (i, (mass, probabilities)) in staged
                .chunks_exact_mut(actions)
                .zip(policy.chunks_exact(actions))
                .enumerate()
            {
                let own = AVERAGE_WEIGHT * (reach[p][i] / self.priors[p][i]);
                for (out, &prob) in mass.iter_mut().zip(probabilities) {
                    *out = own * prob;
                }
            }
            row.scales[0][1] = compact::pack_average(staged, row.average);
            if cells == node.end_offset - node.offset {
                return;
            }
            let child_reach = &mut frame.own[..reach[p].len()];
            for (action, child, next, table) in jobs {
                if table.regrets.is_empty() {
                    continue;
                }
                for ((out, &parent), &probability) in child_reach
                    .iter_mut()
                    .zip(reach[p])
                    .zip(policy[action..].iter().step_by(actions))
                {
                    *out = parent * probability;
                }
                let mut reached = reach;
                reached[p] = child_reach;
                self.visit(
                    child,
                    next,
                    reached,
                    history.child(node, action),
                    table,
                    tail,
                    parallel,
                );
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
                        let Some((action, child, next, table)) = job else {
                            break;
                        };
                        let reached = self.mask(child, reach, &mut worker.own, &mut worker.other);
                        self.visit(
                            child,
                            next,
                            reached,
                            history.child(node, action),
                            table,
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
        for (action, child, next, table) in jobs {
            let reached = self.mask(child, reach, &mut frame.own, &mut frame.other);
            self.visit(
                child,
                next,
                reached,
                history.child(node, action),
                table,
                tail,
                parallel,
            );
        }
    }

    fn predict(
        &self,
        node: &Node,
        actor: usize,
        reach: Reaches<'_>,
        history: History,
        regrets: &mut [f64],
        masses: &mut [f64],
        equity: &mut [f64],
    ) {
        let kernel = self.context_kernel[node.context];
        let strengths = &self.strengths[kernel];
        let stats = RangeStats::new(strengths, reach);
        let features = super::conditioned::Features::new(node, actor, history, stats);
        let strength = &strengths[actor];
        let equity = super::context::line_equity(
            &self.hands[kernel],
            strength,
            actor,
            reach[1 - actor],
            node.state.board.len() == 5,
            equity,
            masses,
        );
        let street = node.state.board.len() - 3;
        // Masses include the opposing prior, its actions and current card
        // blockers. The public chance factor belongs only in regret units.
        let weight = REGRET_WEIGHT * self.pot / [1.0, 45.0, 45.0 * 44.0][street];
        let fallback = self.mass_floor / [990.0, 44.0, 1.0][street];
        for (i, (row, &mass)) in regrets
            .chunks_exact_mut(node.actions.len())
            .zip(masses.iter())
            .enumerate()
        {
            let prior_mass = strength.mass[i];
            if prior_mass == 0.0 {
                row.fill(0.0);
                continue;
            }
            features.predict(equity[i], strength.percentile[i], row);
            // Retain a prior for off-policy defenses when an earlier action
            // assigns zero or a very small reach to compatible opponents.
            let scale = weight * mass.max(prior_mass * fallback);
            for regret in row {
                *regret *= scale;
            }
        }
    }

    fn mask<'a>(
        &self,
        child: usize,
        reach: Reaches<'_>,
        first: &'a mut [f64],
        second: &'a mut [f64],
    ) -> Reaches<'a> {
        let valid = &self.hands[self.context_kernel[self.nodes[child].context]].valid;
        let first = &mut first[..reach[0].len()];
        let second = &mut second[..reach[1].len()];
        super::super::mask_reach(reach[0], &valid[0], first);
        super::super::mask_reach(reach[1], &valid[1], second);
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
    fn conditioned_seed_scales_turn_regrets_by_reaching_compatible_weight() {
        let fixtures: serde_json::Value = serde_json::from_str(include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../data/postflop/reference-v1.json"
        )))
        .unwrap();
        let fixture = fixtures["fixtures"]
            .as_array()
            .unwrap()
            .iter()
            .find(|fixture| fixture["id"] == "flop-checkdown")
            .unwrap();
        let mut spec: GameSpec = serde_json::from_value(fixture["game"].clone()).unwrap();
        spec.betting.max_raises = Some(0);
        spec.betting.include_all_in = false;
        for street in &mut spec.betting.streets {
            street.bets = [vec![], vec![]];
            street.raises = [vec![], vec![]];
        }
        let bet = Size::Pot { basis_points: 5000 };
        spec.betting.streets[0].bets = [vec![bet.clone()], vec![bet.clone()]];
        spec.betting.streets[1].bets[0].push(bet);
        spec.ranges = [[[45, 46], [48, 49]], [[40, 41], [45, 47]]].map(|cards| {
            cards
                .into_iter()
                .zip([1.0, 3.0])
                .map(|([a, b], weight)| ComboWeight {
                    combo_key: Combo::new(a, b).key() as u16,
                    weight,
                })
                .collect()
        });
        let game = spec.validate().unwrap();
        let (nodes, boards, cells) = tree::build(&game, 80_000, TrainingSchedule::Classic).unwrap();
        let support = Arc::new(Support::new(&game));
        let hands: Vec<_> = boards
            .iter()
            .map(|board| Hands::new(support.clone(), board))
            .collect();
        let context_kernel: Vec<_> = (0..boards.len()).collect();
        let run = |workers: &mut [scratch::ParallelFrame]| {
            let mut regrets = vec![0; cells];
            let mut average = vec![0; cells];
            let mut scales = vec![[0.0; 2]; nodes.len()];
            seed(
                &game,
                &nodes,
                &boards,
                &hands,
                &context_kernel,
                &mut regrets,
                &mut average,
                &mut scales,
                &mut scratch::frames(&nodes, 2, false),
                workers,
            )
            .unwrap();
            (regrets, average, scales)
        };
        let (regrets, average, scales) = run(&mut []);
        // The independent two-pass walk propagates unit root reach per
        // hand. Unequal input weights must not leak into the average.
        let mut expected = vec![0; cells];
        let mut reference = scales.clone();
        crate::river::training::seed_average::seed(
            &game,
            &nodes,
            &hands,
            &context_kernel,
            &regrets,
            &mut expected,
            &mut reference,
            AVERAGE_WEIGHT,
            &mut scratch::frames(&nodes, 2, false),
            &mut [],
        )
        .unwrap();
        assert_eq!(average, expected);
        let decoded = |id: usize| {
            let mut dest = [0.0; 4];
            let offset = nodes[id].offset;
            compact::unpack_regret(&regrets[offset..offset + 4], scales[id][0], &mut dest);
            dest
        };
        let flop_ip = nodes[0].children[0];
        let mut ip = [0.0; 4];
        RiverSolve::normalize(&decoded(flop_ip), &mut ip, 2);
        let chance = &nodes[nodes[flop_ip].children[0]];
        let turn = chance.children[chance.cards.iter().position(|&card| card == 45).unwrap()];
        let oop = decoded(turn);
        assert_eq!(&oop[..2], &[0.0; 2]);

        // Only IP's first holding survives the arrival and its path weight
        // is its original range weight times its packed flop check frequency.
        let ip_prior = game.spec.ranges[1][0].weight;
        let pot = nodes[0].state.pot() as f64 / f64::from(game.spec.units_per_bb);
        let expected = REGRET_WEIGHT * pot / 45.0 * ip_prior * ip[0].max(OFF_POLICY_MASS);
        assert!((oop[2] + oop[3] - expected).abs() < 5e-5 * expected);

        #[cfg(all(feature = "parallel", not(target_arch = "wasm32")))]
        {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(2)
                .build()
                .unwrap();
            let parallel = pool.install(|| run(&mut scratch::parallel_frames(&nodes, 2, 2)));
            assert_eq!(parallel, (regrets, average, scales));
        }
    }
}
