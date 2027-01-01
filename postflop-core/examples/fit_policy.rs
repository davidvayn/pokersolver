use postflop_core::river::{fit_conditioned_policy, fit_policy};
use std::io::{self, Read};
use std::path::{Path, PathBuf};

fn write_checkpoint(path: &Path, bytes: &[u8]) -> io::Result<()> {
    let mut temporary = path.as_os_str().to_owned();
    temporary.push(format!(".tmp-{}", std::process::id()));
    let temporary = PathBuf::from(temporary);
    std::fs::write(&temporary, bytes)?;
    std::fs::rename(temporary, path)
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    const USAGE: &str =
        "usage: fit_policy [--conditioned] MODEL [STATE_OUTPUT [STATE_INPUT]] < TEACHERS.json";
    let mut args = std::env::args_os().skip(1);
    let first = args.next().ok_or(USAGE)?;
    let conditioned = first == "--conditioned";
    let output = PathBuf::from(if conditioned {
        args.next().ok_or(USAGE)?
    } else {
        first
    });
    let state_output = args.next().map(PathBuf::from);
    let state_input = args.next().map(PathBuf::from);
    if args.next().is_some() {
        return Err(USAGE.into());
    }
    if state_output.as_ref() == Some(&output) || state_input.as_ref() == Some(&output) {
        return Err("model and fitting state require different paths".into());
    }
    let initial = state_input.map(std::fs::read).transpose()?;
    let mut input = String::new();
    io::stdin().read_to_string(&mut input)?;
    let checkpoint = |model: &[u8], state: &[u8]| {
        if let Some(path) = &state_output {
            write_checkpoint(path, state)?;
        }
        write_checkpoint(&output, model)
    };
    if conditioned {
        fit_conditioned_policy(&input, initial.as_deref(), checkpoint)?;
    } else {
        fit_policy(&input, initial.as_deref(), checkpoint)?;
    }
    Ok(())
}
