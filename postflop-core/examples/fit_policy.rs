use postflop_core::river::fit_policy;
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
    const USAGE: &str = "usage: fit_policy MODEL [STATE_OUTPUT [STATE_INPUT]] < TEACHERS.json";
    let mut args = std::env::args_os().skip(1);
    let output = args.next().map(PathBuf::from).ok_or(USAGE)?;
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
    fit_policy(&input, initial.as_deref(), |model, state| {
        if let Some(path) = &state_output {
            write_checkpoint(path, state)?;
        }
        write_checkpoint(&output, model)
    })?;
    Ok(())
}
