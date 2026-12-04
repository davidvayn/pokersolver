//! One-shot native audit adapter; no regrets or resumable state are exported.
use postflop_core::{river::RiverSolve, CoreError};
use serde_json::{json, Value};
use std::io::{self, Read};
use std::time::Instant;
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
        if let Some(o) = request.as_object_mut() {
            o.remove("iterations");
            o.remove("dump");
            o.remove("path");
        }
        let start = Instant::now();
        let mut solver = RiverSolve::from_json(&request.to_string())?;
        let preparation_ms = start.elapsed().as_secs_f64() * 1000.0;
        let start = Instant::now();
        let mut left = iterations as u32;
        while left > 0 {
            let count = left.min(64);
            solver.step(count)?;
            left -= count;
        }
        let training_ms = start.elapsed().as_secs_f64() * 1000.0;
        let start = Instant::now();
        let snapshot = solver.check()?;
        let qualification_ms = start.elapsed().as_secs_f64() * 1000.0;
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
            json!({"snapshot":snapshot,"view":view,"dump":dump,"phases":{"preparationMs":preparation_ms,"trainingMs":training_ms,"qualificationMs":qualification_ms,"firstViewMs":first_view_ms}}),
        )
    })();
    match result {
        Ok(value) => println!("{}", json!({"ok":true,"result":value})),
        Err(error) => println!("{}", json!({"ok":false,"error":error})),
    }
}
