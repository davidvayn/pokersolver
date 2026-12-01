use std::io::{Read, Write};
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut request = String::new();
    std::io::stdin()
        .take(postflop_core::game::MAX_REQUEST_BYTES as u64 + 1)
        .read_to_string(&mut request)?;
    postflop_core::postflop_reset_allocation_peak();
    let reply = postflop_core::request_json(&request);
    std::io::stdout().write_all(reply.as_bytes())?;
    std::io::stdout().write_all(b"\n")?;
    if std::env::args().any(|a| a == "--allocation-stats") {
        eprintln!("{}", postflop_core::postflop_allocation_stats());
    }
    Ok(())
}
