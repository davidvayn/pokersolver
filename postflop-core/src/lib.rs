//! Game contracts and pure mathematics, without models, files, browser APIs or training.
pub mod allocation;
pub mod cards;
pub mod evaluator;
pub mod game;
pub mod memory;
pub mod payoff;
pub mod protocol;
pub mod river;
pub mod rules;

pub use game::{GameSpec, ValidatedGame};
pub use protocol::request_json;
#[cfg(all(feature = "wasm-threads", target_arch = "wasm32"))]
pub use wasm_bindgen_rayon::init_thread_pool;

#[cfg(feature = "wasm")]
use wasm_bindgen::prelude::*;

#[cfg_attr(feature = "wasm", wasm_bindgen)]
pub fn postflop_request(json: &str) -> String {
    request_json(json)
}

/// Solving-layout preflight, including bounded compute lanes, without creating
/// policies, launching workers or conflating this with M1's proposed layout.
#[cfg_attr(feature = "wasm", wasm_bindgen)]
pub fn postflop_solver_plan(json: &str, workers: u32) -> String {
    match river::RiverSolve::plan(json, workers as usize) {
        Ok(plan) => serde_json::json!({"ok":true,"result":plan}).to_string(),
        Err(error) => serde_json::json!({"ok":false,"error":error}).to_string(),
    }
}

#[cfg_attr(feature = "wasm", wasm_bindgen)]
pub fn postflop_allocation_stats() -> String {
    serde_json::to_string(&allocation::stats()).expect("finite allocation counters")
}

#[cfg_attr(feature = "wasm", wasm_bindgen)]
pub fn postflop_reset_allocation_peak() {
    allocation::reset_peak();
}

#[cfg(feature = "wasm")]
#[wasm_bindgen]
pub struct RiverSession {
    inner: river::RiverSolve,
}
#[cfg(feature = "wasm")]
fn js_error(error: CoreError) -> JsValue {
    JsValue::from_str(&error.to_string())
}
#[cfg(feature = "wasm")]
#[wasm_bindgen]
impl RiverSession {
    #[wasm_bindgen(constructor)]
    pub fn new(json: &str) -> Result<RiverSession, JsValue> {
        Ok(Self {
            inner: river::RiverSolve::from_json(json).map_err(js_error)?,
        })
    }
    pub fn game_key(&self) -> String {
        self.inner.game_key().into()
    }
    /// Additional workspace for a comparison of two live, qualified studies.
    pub fn audit_scratch_bytes(&self) -> u32 {
        river::expanded::AUDIT_SCRATCH_BYTES as u32
    }
    /// Borrow both policies in the same WASM instance. Never materialize a
    /// full tree in JavaScript or change the strategy pinned for navigation.
    pub fn audit_expanded(&self, expanded: &RiverSession) -> Result<String, JsValue> {
        let report = self
            .inner
            .audit_expanded(&expanded.inner)
            .map_err(js_error)?;
        serde_json::to_string(&report).map_err(|e| JsValue::from_str(&e.to_string()))
    }
    pub fn step(&mut self, count: u32) -> Result<(), JsValue> {
        self.inner.step(count).map_err(js_error)
    }
    pub fn warm_start_from(&mut self, source: &RiverSession, strength: f64) -> Result<(), JsValue> {
        self.inner
            .warm_start_from(&source.inner, strength)
            .map_err(js_error)
    }
    pub fn freeze_for_expansion(&mut self) -> Result<(), JsValue> {
        self.inner.freeze_for_expansion().map_err(js_error)
    }
    pub fn has_warm_regrets(&self) -> bool {
        self.inner.has_warm_regrets()
    }
    pub fn release_warm_regrets(&mut self) {
        self.inner.release_warm_regrets()
    }
    pub fn finish_training(&mut self) -> Result<(), JsValue> {
        self.inner.finish_training().map_err(js_error)
    }
    pub fn check(&mut self) -> Result<String, JsValue> {
        serde_json::to_string(&self.inner.check().map_err(js_error)?)
            .map_err(|e| JsValue::from_str(&e.to_string()))
    }
    /// The worker needs quality on every check, but an identity only when
    /// it can serve the policy. The public check() still hashes every result.
    pub fn checkpoint(&mut self) -> Result<String, JsValue> {
        match self.inner.checkpoint().map_err(js_error)? {
            Ok(snapshot) => serde_json::to_string(&snapshot),
            Err(quality) => serde_json::to_string(&serde_json::json!({
                "iterations": self.inner.iterations(),
                "gameKey": self.inner.game_key(),
                "quality": quality,
            })),
        }
        .map_err(|e| JsValue::from_str(&e.to_string()))
    }
    pub fn view(&self, strategy_key: &str, path_json: &str) -> Result<String, JsValue> {
        if path_json.len() > 32768 {
            return Err(JsValue::from_str("path exceeds 32KiB"));
        }
        let path: Vec<String> =
            serde_json::from_str(path_json).map_err(|e| JsValue::from_str(&e.to_string()))?;
        serde_json::to_string(&self.inner.view(strategy_key, &path).map_err(js_error)?)
            .map_err(|e| JsValue::from_str(&e.to_string()))
    }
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
