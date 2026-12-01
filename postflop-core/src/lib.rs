//! Game contracts and pure mathematics, without models, files, browser APIs or training.
pub mod allocation;
pub mod cards;
pub mod evaluator;
pub mod game;
pub mod memory;
pub mod payoff;
pub mod protocol;
pub mod rules;

pub use game::{GameSpec, ValidatedGame};
pub use protocol::request_json;

#[cfg(feature = "wasm")]
use wasm_bindgen::prelude::*;

#[cfg_attr(feature = "wasm", wasm_bindgen)]
pub fn postflop_request(json: &str) -> String {
    request_json(json)
}

#[cfg_attr(feature = "wasm", wasm_bindgen)]
pub fn postflop_allocation_stats() -> String {
    serde_json::to_string(&allocation::stats()).expect("finite allocation counters")
}

#[cfg_attr(feature = "wasm", wasm_bindgen)]
pub fn postflop_reset_allocation_peak() {
    allocation::reset_peak();
}

#[derive(Clone, Debug, serde::Serialize)]
#[serde(rename_all = "camelCase")]
pub struct CoreError {
    pub code: &'static str,
    pub message: String,
}

pub(crate) fn invalid(code: &'static str, message: impl Into<String>) -> CoreError {
    CoreError {
        code,
        message: message.into(),
    }
}

impl std::fmt::Display for CoreError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}: {}", self.code, self.message)
    }
}
impl std::error::Error for CoreError {}
