//! One-shot native audit adapter; no regrets or resumable state are exported.
use postflop_core::{river::RiverSolve, CoreError};
use serde::Deserialize;
use serde_json::{json, Value};
use std::io::{self, Read};
use std::time::Instant;

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct WarmStartReplay {
    game: Value,
    training_schedule: Option<String>,
    iterations: u32,
    strategy_key: String,
    strength: f64,
}

fn train_to(solver: &mut RiverSolve, checkpoint: u32) -> Result<(), CoreError> {
    let mut left = checkpoint - solver.iterations();
    while left > 0 {
        let count = left.min(64);
        solver.step(count)?;
        left -= count;
    }
    Ok(())
}

fn replay_source(
    origin: &WarmStartReplay,
    options: Option<&Value>,
) -> Result<RiverSolve, CoreError> {
    if !(1..=1_000_000).contains(&origin.iterations)
        || origin.strategy_key.len() != 64
        || !origin
            .strategy_key
            .bytes()
            .all(|byte| matches!(byte, b'0'..=b'9' | b'a'..=b'f'))
    {
        return Err(CoreError {
            code: "warm-start",
            message: "source requires 1..1 million iterations and a lowercase strategy key".into(),
        });
    }
    let mut request = json!({ "game": origin.game });
    if let Some(schedule) = &origin.training_schedule {
        request["trainingSchedule"] = json!(schedule);
    }
    if let Some(options) = options {
        request["options"] = options.clone();
    }
    let mut source = RiverSolve::from_json(&request.to_string())?;
    train_to(&mut source, origin.iterations)?;
    let snapshot = source.check()?;
    if !snapshot.quality.qualified || snapshot.strategy_key != origin.strategy_key {
        return Err(CoreError {
            code: "warm-start",
            message: "source replay must qualify and reproduce the supplied strategy key".into(),
        });
    }
    source.freeze_for_expansion()?;
    Ok(source)
}

fn main() {
    let mut input = String::new();
    io::stdin()
        .take(1_048_578)
        .read_to_string(&mut input)
        .unwrap();
    let result = (|| -> Result<Value, CoreError> {
        if input.len() > 1_048_576 {
            return Err(CoreError {
                code: "request-size",
                message: "native audit input exceeds 1MiB".into(),
            });
        }
        let arguments: Vec<_> = std::env::args().skip(1).collect();
        if !arguments.is_empty() {
            if arguments.len() != 2 || arguments[0] != "--solve-plan" {
                return Err(CoreError {
                    code: "arguments",
                    message: "expected --solve-plan 0|4|8|10".into(),
                });
            }
            let workers = arguments[1].parse().map_err(|_| CoreError {
                code: "threads",
                message: "invalid lane count".into(),
            })?;
            return Ok(json!({"plan":RiverSolve::plan(&input, workers)?}));
        }
        let mut request: Value = serde_json::from_str(&input).map_err(|e| CoreError {
            code: "request",
            message: e.to_string(),
        })?;
        let iterations = request
            .get("iterations")
            .and_then(Value::as_u64)
            .unwrap_or(1000);
        if iterations == 0 || iterations > 1_000_000 {
            return Err(CoreError {
                code: "iterations",
                message: "audit iterations must be 1..1 million".into(),
            });
        }
        // Optional native-only convergence probe: one training trajectory, not
        // repeated fresh solves at every checkpoint. The public WASM input is
        // unchanged and only the final qualified view can be served.
        let checkpoints: Vec<u32> = request
            .get("checkpoints")
            .map(|value| serde_json::from_value(value.clone()))
            .transpose()
            .map_err(|e| CoreError {
                code: "checkpoints",
                message: e.to_string(),
            })?
            .unwrap_or_else(|| vec![iterations as u32]);
        if checkpoints.is_empty()
            || checkpoints.len() > 1000
            || checkpoints[0] == 0
            || checkpoints.windows(2).any(|w| w[0] >= w[1])
            || u64::from(*checkpoints.last().unwrap()) != iterations
        {
            return Err(CoreError {
                code: "checkpoints",
                message: "checkpoints must increase from >0 and end at iterations (at most 1000)"
                    .into(),
            });
        }
        let dump = request
            .get("dump")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let path: Vec<String> = serde_json::from_value(
            request.get("path").cloned().unwrap_or(json!([])),
        )
        .map_err(|e| CoreError {
            code: "path",
            message: e.to_string(),
        })?;
        let warm_start = request
            .as_object_mut()
            .and_then(|object| object.remove("warmStartFrom"))
            .map(serde_json::from_value::<WarmStartReplay>)
            .transpose()
            .map_err(|error| CoreError {
                code: "warm-start",
                message: error.to_string(),
            })?;
        if let Some(o) = request.as_object_mut() {
            o.remove("iterations");
            o.remove("dump");
            o.remove("path");
            o.remove("checkpoints");
        }
        let start = Instant::now();
        let source = warm_start
            .as_ref()
            .map(|origin| replay_source(origin, request.get("options")))
            .transpose()?;
        let mut solver = RiverSolve::from_json(&request.to_string())?;
        if let Some((source, origin)) = source.zip(warm_start) {
            solver.warm_start_from(&source, origin.strength)?;
        }
        let preparation_ms = start.elapsed().as_secs_f64() * 1000.0;
        let mut training_ms = 0.0;
        let mut qualification_ms = 0.0;
        let mut checks = Vec::new();
        for checkpoint in checkpoints {
            let start = Instant::now();
            train_to(&mut solver, checkpoint)?;
            training_ms += start.elapsed().as_secs_f64() * 1000.0;
            let start = Instant::now();
            let snapshot = solver.check()?;
            qualification_ms += start.elapsed().as_secs_f64() * 1000.0;
            checks.push(json!({"snapshot":snapshot,"trainingMs":training_ms,"qualificationMs":qualification_ms}));
        }
        let snapshot = solver.snapshot().expect("final checkpoint checked");
        let start = Instant::now();
        let view = if snapshot.quality.qualified {
            Some(solver.view(&snapshot.strategy_key, &path)?)
        } else {
            None
        };
        let first_view_ms = start.elapsed().as_secs_f64() * 1000.0;
        let dump = if dump {
            Some(solver.policy_dump()?)
        } else {
            None
        };
        Ok(
            json!({"snapshot":snapshot,"view":view,"dump":dump,"checks":checks,"phases":{"preparationMs":preparation_ms,"trainingMs":training_ms,"qualificationMs":qualification_ms,"firstViewMs":first_view_ms}}),
        )
    })();
    match result {
        Ok(value) => println!("{}", json!({"ok":true,"result":value})),
        Err(error) => println!("{}", json!({"ok":false,"error":error})),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn replay_requires_the_exact_qualified_source_and_releases_training_state() {
        let fixtures: Value =
            serde_json::from_str(include_str!("../../../data/postflop/reference-v1.json")).unwrap();
        let mut game = fixtures["fixtures"][0]["game"].clone();
        game["betting"]["includeAllIn"] = json!(false);
        game["betting"]["streets"][2]["bets"] = json!([[], []]);
        let mut original = RiverSolve::from_json(&json!({ "game": game }).to_string()).unwrap();
        original.step(1).unwrap();
        let mut origin = WarmStartReplay {
            game,
            training_schedule: None,
            iterations: 1,
            strategy_key: original.check().unwrap().strategy_key,
            strength: 1.0,
        };
        let mut replayed = replay_source(&origin, None).unwrap();
        assert_eq!(
            replayed.qualified_snapshot().unwrap().strategy_key,
            origin.strategy_key
        );
        assert_eq!(replayed.step(1).unwrap_err().code, "training-finished");

        origin.iterations = 2;
        assert_eq!(
            replay_source(&origin, None).err().unwrap().code,
            "warm-start"
        );
    }
}
