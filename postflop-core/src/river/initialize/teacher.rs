//! Offline fitting from packed DCFR averages. Visit the original public tree
//! with reusable node-sized buffers and never materialize a policy dump.
use super::{learned, strengths, Strength};
use crate::{
    invalid,
    river::{RiverSolve, SolveOptions, TrainingSchedule},
    rules::Phase,
    CoreError, GameSpec,
};
use serde::Deserialize;

const MAX_ITERATIONS: u32 = 1_000_000;
// Teach unreachable but compatible rows too, while letting actual play drive
// the loss for branches that matter at the root.
const OFF_POLICY_WEIGHT: f64 = 0.0001;

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct Teacher {
    game: GameSpec,
    #[serde(default)]
    options: SolveOptions,
    training_schedule: TrainingSchedule,
    iterations: u32,
    max_iterations: Option<u32>,
}

#[derive(Default)]
struct Frame {
    policy: Vec<f64>,
    reach: Vec<f64>,
}

struct Fit<'a> {
    solve: &'a RiverSolve,
    strengths: &'a [[Strength; 2]],
    priors: [&'a [f64]; 2],
    trainer: &'a mut learned::Trainer,
    masses: Vec<f64>,
    rows: u64,
}

impl Fit<'_> {
    fn walk(&mut self, id: usize, reach: [&[f64]; 2], chance: f64, stack: &mut [Frame]) {
        let solve = self.solve;
        let node = &solve.nodes[id];
        if node.end_offset == node.offset {
            return;
        }
        let board_len = solve.boards[node.context].len();
        match node.state.phase {
            Phase::Chance => {
                let chance = chance / (48 - board_len) as f64;
                for &child in &node.children {
                    self.walk(child, reach, chance, stack);
                }
            }
            Phase::Decision => {
                if node.actions.len() == 1 {
                    self.walk(node.children[0], reach, chance, stack);
                    return;
                }
                let (frame, tail) = stack.split_first_mut().unwrap();
                let p = node.state.to_act.unwrap() as usize;
                let actions = node.actions.len();
                let width = reach[p].len();
                frame.policy.resize(width * actions, 0.0);
                solve.averages().policy(id, node, &mut frame.policy);

                // The kernel excludes blockers from both reaches. Old board
                // blockers can remain in these vectors because chance only adds cards.
                let strength = &self.strengths[solve.context_kernel[node.context]][p];
                self.masses.resize(width, 0.0);
                solve
                    .kernel(node.context)
                    .masses_into(p, reach[1 - p], &mut self.masses);
                let features = learned::NodeFeatures::new(node, p);
                // The existing strength table stores the sum of compatible
                // mass across future unordered boards before the river.
                let remaining = [45.0 * 44.0 / 2.0, 44.0, 1.0][board_len - 3];
                let scale = chance / solve.game.compatible_mass;
                for (i, row) in frame.policy.chunks_exact(actions).enumerate() {
                    if strength.mass[i] <= 0.0 {
                        continue;
                    }
                    let joint = reach[p][i] * self.masses[i];
                    let prior_joint = self.priors[p][i] * strength.mass[i] / remaining;
                    let weight = (joint + OFF_POLICY_WEIGHT * prior_joint) * scale;
                    self.trainer.observe(
                        &features,
                        strength.equity[i],
                        strength.percentile[i],
                        row,
                        weight,
                    );
                    self.rows += 1;
                }

                frame.reach.resize(width, 0.0);
                for (a, &child) in node.children.iter().enumerate() {
                    let child_node = &solve.nodes[child];
                    if child_node.end_offset == child_node.offset {
                        continue;
                    }
                    for ((out, &parent), row) in frame
                        .reach
                        .iter_mut()
                        .zip(reach[p])
                        .zip(frame.policy.chunks_exact(actions))
                    {
                        *out = parent * row[a];
                    }
                    let mut next = reach;
                    next[p] = &frame.reach;
                    self.walk(child, next, chance, tail);
                }
            }
            Phase::Fold | Phase::Showdown => {}
        }
    }
}

fn collect(solve: &RiverSolve, trainer: &mut learned::Trainer) -> u64 {
    let priors = [solve.priors(0), solve.priors(1)];
    let strengths = strengths(&solve.boards, &solve.hands, &solve.context_kernel, &priors);
    let mut stack: Vec<_> = (0..solve.scratch.len()).map(|_| Frame::default()).collect();
    let mut fit = Fit {
        solve,
        strengths: &strengths,
        priors: priors.each_ref().map(Vec::as_slice),
        trainer,
        masses: Vec::new(),
        rows: 0,
    };
    fit.walk(0, fit.priors, 1.0, &mut stack);
    fit.rows
}

fn train(teacher: Teacher, trainer: &mut learned::Trainer) -> Result<(), CoreError> {
    let max_iterations = teacher.max_iterations.unwrap_or(teacher.iterations);
    if teacher.iterations == 0
        || max_iterations < teacher.iterations
        || max_iterations > MAX_ITERATIONS
        || teacher.options.target_pot_fraction > 0.005
        || !teacher.training_schedule.is_compact()
        || teacher.training_schedule == TrainingSchedule::WideFlopLearned
        || teacher.game.board.len() != 3
    {
        return Err(invalid(
            "teacher",
            "require a cold packed flop schedule, <=0.5% target and 1 <= iterations <= maxIterations <= 1000000",
        ));
    }
    let mut solve =
        RiverSolve::with_schedule(teacher.game, teacher.options, teacher.training_schedule)?;
    eprintln!("training teacher {}", solve.game_key());
    let mut next = teacher.iterations;
    loop {
        while solve.iterations() < next {
            solve.step((next - solve.iterations()).min(64))?;
        }
        let checked = solve.check_frozen(0, false)?;
        let quality = match &checked {
            Ok(snapshot) => &snapshot.quality,
            Err(quality) => quality,
        };
        eprintln!(
            "teacher {} {} updates NashConv {:.6}% of pot (target {:.6}%, {})",
            solve.game_key(),
            solve.iterations(),
            quality.attained_pot_fraction * 100.0,
            quality.requested_pot_fraction * 100.0,
            if quality.qualified {
                "qualified"
            } else {
                "unqualified"
            },
        );
        if quality.qualified {
            solve.finish_training()?;
            break;
        }
        if next == max_iterations {
            return Err(invalid(
                "teacher",
                "teacher did not reach its requested target",
            ));
        }
        next = (next + 64).min(max_iterations);
    }
    let rows = collect(&solve, trainer);
    if rows == 0 {
        return Err(invalid(
            "teacher",
            "teacher has no compatible strategic rows",
        ));
    }
    eprintln!("collected {rows} rows for {}", solve.game_key());
    Ok(())
}

/// Fit an initializer from a JSON array of native packed DCFR teachers and
/// emit the current model and lossless fitting state after each teacher.
pub fn fit_policy(
    input: &str,
    previous_state: Option<&[u8]>,
    mut checkpoint: impl FnMut(&[u8], &[u8]) -> std::io::Result<()>,
) -> Result<(), CoreError> {
    let teachers: Vec<Teacher> =
        serde_json::from_str(input).map_err(|err| invalid("teacher", err.to_string()))?;
    if teachers.is_empty() {
        return Err(invalid(
            "teacher",
            "supply at least one packed flop teacher",
        ));
    }
    let mut trainer = if let Some(state) = previous_state {
        learned::Trainer::decode_state(state)
            .ok_or_else(|| invalid("teacher", "invalid or incompatible fitting state"))?
    } else {
        learned::Trainer::new()
    };
    for teacher in teachers {
        train(teacher, &mut trainer)?;
        checkpoint(&trainer.finish(), &trainer.encode_state())
            .map_err(|err| invalid("teacher-output", err.to_string()))?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn rejects_self_training_unqualified_and_corrupt_inputs_before_writing() {
        let fixtures: serde_json::Value =
            serde_json::from_str(include_str!("../../../../data/postflop/reference-v1.json"))
                .unwrap();
        let mut game: GameSpec =
            serde_json::from_value(fixtures["fixtures"][4]["game"].clone()).unwrap();
        game.board.truncate(3);
        let mut teacher = json!({
            "game": game,
            "trainingSchedule": "wide-flop-learned",
            "iterations": 1,
            "options": { "targetPotFraction": 1e-10, "memoryBudgetBytes": 2_000_000_000u64 }
        });
        let fit = |teacher: &serde_json::Value, state| {
            fit_policy(&json!([teacher]).to_string(), state, |_, _| {
                panic!("invalid teachers cannot publish a model")
            })
            .unwrap_err()
        };
        assert_eq!(fit(&teacher, None).code, "teacher");
        teacher["trainingSchedule"] = json!("wide-flop-cycle");
        assert_eq!(fit(&teacher, Some(&b"malformed"[..])).code, "teacher");
        assert!(fit(&teacher, None).message.contains("did not reach"));
    }
}
