//! Pinned, one-sided reconstruction recipe. It stores no replaced IP bet policy
//! and no per-river private-pair payoff tables. One child is materialized at a
//! time. Untouched policy rows remain explicit, not guessed or re-trained.
use super::{
    continuation::{Family, Problem, RetainedPolicy},
    fixtures,
};
use postflop_core::{GameSpec, ValidatedGame};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Summary {
    pub id: String,
    pub board: Vec<u8>,
    pub retained: RetainedPolicy,
    pub take_value: Vec<f64>,
    pub baseline_nash_conv_bb: f64,
    pub chance_weight: f64,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Recipe {
    pub schema_version: u32,
    pub recipe_key: String,
    pub id: String,
    pub game: GameSpec,
    pub game_key: String,
    pub source_strategy_key: String,
    pub source_nash_conv_bb: f64,
    pub preparation_ms: f64,
    pub preparation_peak_bytes: usize,
    pub children: Vec<Summary>,
}
impl Recipe {
    pub fn from_family(f: &Family) -> Self {
        let mut r = Self {
            schema_version: 1,
            recipe_key: String::new(),
            id: f.id.clone(),
            game: fixtures::specification(&f.id),
            game_key: f.game_key.clone(),
            source_strategy_key: f.source_strategy_key.clone(),
            source_nash_conv_bb: f.source_nash_conv_bb,
            preparation_ms: f.preparation_ms,
            preparation_peak_bytes: f.preparation_peak_bytes,
            children: f
                .problems
                .iter()
                .map(|p| Summary {
                    id: p.id.clone(),
                    board: p.board.clone(),
                    retained: p.retained.clone(),
                    take_value: p.take_value.clone(),
                    baseline_nash_conv_bb: p.baseline_nash_conv_bb,
                    chance_weight: p.chance_weight,
                })
                .collect(),
        };
        r.recipe_key = r.identity();
        r
    }
    fn identity(&self) -> String {
        // Measured wall time/allocator counters are deliberately not strategy
        // identity. The original game, CFV safeguards and untouched policy ARE.
        let bytes = serde_json::to_vec(&(
            self.schema_version,
            &self.id,
            &self.game,
            &self.game_key,
            &self.source_strategy_key,
            self.source_nash_conv_bb,
            &self.children,
        ))
        .unwrap();
        format!("{:x}", Sha256::digest(bytes))
    }
    pub fn validate(&self) -> ValidatedGame {
        assert_eq!(self.schema_version, 1);
        assert_eq!(
            self.recipe_key,
            self.identity(),
            "changed reconstruction recipe"
        );
        let game = self.game.clone().validate().unwrap();
        assert_eq!(game.key, self.game_key);
        assert!(game.spec.ranges.iter().all(|r| r.len() <= 64));
        assert!(!self.children.is_empty() && self.children.len() <= 49);
        let actual: std::collections::BTreeSet<_> =
            self.children.iter().map(|c| c.board.clone()).collect();
        assert_eq!(actual.len(), self.children.len(), "duplicate public child");
        let expected: std::collections::BTreeSet<_> = if game.spec.board.len() == 5 {
            std::iter::once(game.spec.board.clone()).collect()
        } else {
            assert_eq!(game.spec.board.len(), 4);
            (0..52)
                .filter(|c| !game.spec.board.contains(c))
                .filter_map(|card| {
                    let mut b = game.spec.board.clone();
                    b.push(card);
                    game.has_compatible_deal(&b).then_some(b)
                })
                .collect()
        };
        assert_eq!(
            actual, expected,
            "recipe must cover every compatible public arrival"
        );
        assert!((self.children.iter().map(|c| c.chance_weight).sum::<f64>() - 1.0).abs() < 1e-12);
        let nash: f64 = self
            .children
            .iter()
            .map(|c| c.chance_weight * c.baseline_nash_conv_bb)
            .sum();
        assert!((nash - self.source_nash_conv_bb).abs() < 1e-8);
        game
    }
    pub fn materialize(&self, game: &ValidatedGame, index: usize) -> Problem {
        assert_eq!(
            game.key, self.game_key,
            "reconstruction cannot change the pinned game"
        );
        let c = &self.children[index];
        let mut p = fixtures::materialize(
            &self.id,
            game,
            c.board.clone(),
            &self.source_strategy_key,
            c.retained.clone(),
        );
        assert_eq!(p.id, c.id);
        assert!((p.chance_weight - c.chance_weight).abs() < 1e-12);
        p.take_value = c.take_value.clone();
        p.baseline_nash_conv_bb = c.baseline_nash_conv_bb;
        assert!(p.blueprint.is_none());
        p.validate();
        p
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn even_a_self_consistent_fingerprint_cannot_hide_a_missing_arrival() {
        let f = fixtures::prepare("turn-8-stream");
        let mut r = Recipe::from_family(&f);
        r.children.pop();
        r.recipe_key = r.identity();
        assert!(std::panic::catch_unwind(|| r.validate()).is_err());
    }
}
