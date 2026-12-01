use crate::{
    game::{digest, GameSpec, MAX_REQUEST_BYTES},
    invalid, memory, payoff,
    rules::{Action, State},
    CoreError,
};
use serde::{Deserialize, Serialize};

#[derive(Debug, Deserialize, Serialize)]
#[serde(tag = "kind", rename_all = "kebab-case", deny_unknown_fields)]
pub enum Event {
    Action { id: String },
    Card { card: u8 },
}
#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct Request {
    pub schema_version: u32,
    pub op: String,
    pub game: GameSpec,
    #[serde(default)]
    pub events: Vec<Event>,
    pub showdown: Option<[[u8; 2]; 2]>,
}
#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Inspection {
    pub game_key: String,
    pub node_key: String,
    pub canonical_game: GameSpec,
    pub canonical_game_json: String,
    pub compatible_mass: f64,
    pub starting_pot: u64,
    pub ev_basis: &'static str,
    pub utility_sum: u64,
    pub state: State,
    pub actions: Vec<Action>,
    pub settlement: Option<payoff::Settlement>,
    pub memory: memory::MemoryPlan,
    pub policy_available: bool,
}

pub fn inspect(req: Request) -> Result<Inspection, CoreError> {
    if req.schema_version != 1 || !["inspect", "replay"].contains(&req.op.as_str()) {
        return Err(invalid("schema", "unsupported request schema or operation"));
    }
    if req.events.len() > 256
        || req.op == "inspect" && (!req.events.is_empty() || req.showdown.is_some())
    {
        return Err(invalid(
            "request",
            "inspect has no events/private cards; replay has at most 256 events",
        ));
    }
    let game = req.game.validate()?;
    let mut state = game.root();
    for e in &req.events {
        state = match e {
            Event::Action { id } => state.play(id, &game.spec.betting)?,
            Event::Card { card } => {
                let next = state.deal(*card, &game.spec.betting)?;
                if !game.has_compatible_deal(&next.board) {
                    return Err(invalid(
                        "chance",
                        "public arrival has zero compatible root-range support",
                    ));
                }
                next
            }
        };
    }
    let settlement = payoff::settle(&game, &state, req.showdown)?;
    let actions = state.actions(&game.spec.betting);
    let mut node = game.key.as_bytes().to_vec();
    node.extend(serde_json::to_vec(&req.events).map_err(|e| invalid("encoding", e.to_string()))?);
    Ok(Inspection {
        game_key: game.key.clone(),
        node_key: digest(&node),
        canonical_game: game.spec.clone(),
        canonical_game_json: serde_json::to_string(&game.spec)
            .map_err(|e| invalid("encoding", e.to_string()))?,
        compatible_mass: game.compatible_mass,
        starting_pot: game.starting_pot(),
        ev_basis: "incremental-from-study-root",
        utility_sum: game.starting_pot(),
        state,
        actions,
        settlement,
        memory: memory::estimate(&game),
        policy_available: false,
    })
}

pub fn request_json(json: &str) -> String {
    let result = if json.len() > MAX_REQUEST_BYTES {
        Err(invalid("request-size", "request exceeds 1MiB input bound"))
    } else {
        serde_json::from_str::<Request>(json)
            .map_err(|e| invalid("request", e.to_string()))
            .and_then(inspect)
    };
    match result {
        Ok(result) => {
            serde_json::to_string(&serde_json::json!({"schemaVersion":1,"ok":true,"result":result}))
                .expect("validated finite response")
        }
        Err(error) => {
            serde_json::to_string(&serde_json::json!({"schemaVersion":1,"ok":false,"error":error}))
                .expect("error envelope")
        }
    }
}
