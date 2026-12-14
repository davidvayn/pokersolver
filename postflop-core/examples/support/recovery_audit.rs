//! Pairwise audit of a CFR-D recipe and the actual recovered policy rows.
//! Holds compact per-cut receipts, not the joint strategy or another child tree.
use super::cfrd::{Reaches, Recipe, Record, Tree, Values as NativeValues, Vectors};
use postflop_core::{
    cards::{all_combos, Combo},
    evaluator::evaluate,
    rules::{BettingRules, Phase, State},
    ValidatedGame,
};
use serde::Serialize;
use sha2::{Digest, Sha256};
use std::{
    cmp::Ordering,
    collections::{BTreeMap, BTreeSet},
};

type Result<T> = std::result::Result<T, String>;

#[derive(Default)]
struct Values {
    profile: Reaches,
    best: Reaches,
}

impl Values {
    fn new(actor: Option<usize>, counts: [usize; 2]) -> Self {
        let mut out = Self::default();
        if let Some(p) = actor {
            out.best[p][..counts[p]].fill(f64::NEG_INFINITY);
        }
        out
    }

    fn compare(&self, other: &NativeValues) -> Result<f64> {
        let mut max = 0.0f64;
        for (own, native) in self
            .profile
            .iter()
            .flatten()
            .zip(other.profile.iter().flatten())
            .chain(self.best.iter().flatten().zip(other.best.iter().flatten()))
        {
            if !own.is_finite() || !native.is_finite() {
                return Err("nonfinite counterfactual value".into());
            }
            max = max.max((own - native).abs());
        }
        Ok(max)
    }

    fn conservation(&self, reach: &Reaches) -> f64 {
        self.profile
            .iter()
            .flatten()
            .zip(reach.iter().flatten())
            .map(|(value, mass)| value * mass)
            .sum::<f64>()
            .abs()
    }
}

struct Pair {
    hands: [usize; 2],
    blockers: u64,
    prior: f64,
}

struct Pairwise {
    game: ValidatedGame,
    counts: [usize; 2],
    holes: [Vec<Combo>; 2],
    pairs: Vec<Pair>,
    pot: f64,
    root_reach: Reaches,
}

fn mask(cards: &[u8]) -> u64 {
    cards.iter().fold(0, |bits, &card| bits | (1 << card))
}

impl Pairwise {
    fn new(game: ValidatedGame) -> Result<Self> {
        let counts = game.spec.ranges.each_ref().map(Vec::len);
        if counts.iter().any(|n| !(1..=8).contains(n)) {
            return Err("the native audit requires one to eight exact hands per seat".into());
        }
        let all = all_combos();
        let holes = game.spec.ranges.each_ref().map(|range| {
            range
                .iter()
                .map(|h| all[h.combo_key as usize])
                .collect::<Vec<_>>()
        });
        let mut pairs = Vec::new();
        for (i, first) in holes[0].iter().enumerate() {
            for (j, second) in holes[1].iter().enumerate() {
                if !first.overlaps(*second) {
                    pairs.push(Pair {
                        hands: [i, j],
                        blockers: mask(&first.cards()) | mask(&second.cards()),
                        prior: game.spec.ranges[0][i].weight * game.spec.ranges[1][j].weight,
                    });
                }
            }
        }
        let mass: f64 = pairs.iter().map(|pair| pair.prior).sum();
        if !(mass.is_finite() && mass > 0.0) || (mass - game.compatible_mass).abs() > 1e-12 {
            return Err("independent compatible joint prior disagrees with the game".into());
        }
        for pair in &mut pairs {
            pair.prior /= mass;
        }
        let pot = game.starting_pot() as f64 / f64::from(game.spec.units_per_bb);
        let mut root_reach = Reaches::default();
        for p in 0..2 {
            root_reach[p][..counts[p]].fill(1.0);
        }
        Ok(Self {
            game,
            counts,
            holes,
            pairs,
            pot,
            root_reach,
        })
    }

    fn fraction(&self, board: &[u8]) -> f64 {
        (self.game.spec.board.len()..board.len()).fold(1.0, |f, before| f / (48 - before) as f64)
    }

    fn masses(&self, board: &[u8], reach: &Reaches) -> Reaches {
        let mut masses = Reaches::default();
        let board_bits = mask(board);
        let fraction = self.fraction(board);
        for pair in &self.pairs {
            if pair.blockers & board_bits == 0 {
                let [i, j] = pair.hands;
                masses[0][i] += pair.prior * fraction * reach[1][j];
                masses[1][j] += pair.prior * fraction * reach[0][i];
            }
        }
        masses
    }

    fn terminal(&self, state: &State, reach: &Reaches) -> Values {
        // An all-in has no additional policy rows but still integrates every
        // legal ordered arrival. The public chance density belongs to the
        // private pair at the leaf; it never becomes a new opponent belief.
        if state.phase == Phase::Chance {
            let mut out = Values::default();
            for card in 0..52 {
                if !state.board.contains(&card) {
                    let next = state
                        .deal(card, &self.game.spec.betting)
                        .expect("legal all-in arrival");
                    let child = self.terminal(&next, reach);
                    for p in 0..2 {
                        for h in 0..self.counts[p] {
                            out.profile[p][h] += child.profile[p][h];
                        }
                    }
                }
            }
            out.best = out.profile;
            return out;
        }

        let mut out = Values::default();
        let public = mask(&state.board);
        let fraction = self.fraction(&state.board);
        let matched = state.street_bets[0].min(state.street_bets[1]);
        let pot = state.pot_before_street + 2 * matched;
        let awards = [[0, pot], [pot - pot / 2, pot / 2], [pot, 0]];
        let payoff = awards.map(|award| {
            std::array::from_fn::<_, 2, _>(|p| {
                let chips = state.stacks[p] + state.street_bets[p] - matched + award[p];
                (chips as i64 - self.game.spec.stacks[p] as i64) as f64
                    / f64::from(self.game.spec.units_per_bb)
                    - self.pot / 2.0
            })
        });

        let ranks = (state.phase == Phase::Showdown).then(|| {
            self.holes.each_ref().map(|hands| {
                hands
                    .iter()
                    .map(|hand| {
                        (mask(&hand.cards()) & public == 0).then(|| {
                            let mut cards = [0u8; 7];
                            cards[..5].copy_from_slice(&state.board);
                            cards[5..].copy_from_slice(&hand.cards());
                            evaluate(&cards)
                        })
                    })
                    .collect::<Vec<_>>()
            })
        });
        for pair in &self.pairs {
            if pair.blockers & public != 0 {
                continue;
            }
            let [i, j] = pair.hands;
            let values = if let Some(ranks) = &ranks {
                payoff[match ranks[0][i].unwrap().cmp(&ranks[1][j].unwrap()) {
                    Ordering::Less => 0,
                    Ordering::Equal => 1,
                    Ordering::Greater => 2,
                }]
            } else {
                payoff[if state.winner == Some(0) { 2 } else { 0 }]
            };
            let weight = pair.prior * fraction;
            out.profile[0][i] += weight * reach[1][j] * values[0];
            out.profile[1][j] += weight * reach[0][i] * values[1];
        }
        out.best = out.profile;
        out
    }

    fn backup(
        &self,
        state: &State,
        reach: &Reaches,
        policy: Option<&[f64]>,
        edges: Vec<(String, State)>,
        mut visit: impl FnMut(usize, &str, State, &Reaches) -> Result<Values>,
    ) -> Result<Values> {
        let actor = state.to_act.map(usize::from);
        let mut out = Values::new(actor, self.counts);
        if closed(state) {
            return Ok(self.terminal(state, reach));
        }
        let width = edges.len();
        for (a, (event, next)) in edges.into_iter().enumerate() {
            let mut child_reach = *reach;
            if let Some(p) = actor {
                let policy = policy.expect("validated decision policy");
                for h in 0..self.counts[p] {
                    child_reach[p][h] *= policy[h * width + a];
                }
            }
            let child = visit(a, &event, next, &child_reach)?;
            for p in 0..2 {
                for h in 0..self.counts[p] {
                    if Some(p) == actor {
                        out.profile[p][h] += policy.unwrap()[h * width + a] * child.profile[p][h];
                        out.best[p][h] = out.best[p][h].max(child.best[p][h]);
                    } else {
                        out.profile[p][h] += child.profile[p][h];
                        out.best[p][h] += child.best[p][h];
                    }
                }
            }
        }
        Ok(out)
    }
}

fn closed(state: &State) -> bool {
    matches!(state.phase, Phase::Fold | Phase::Showdown)
        || state.phase == Phase::Chance && state.stacks.contains(&0)
}

fn edges(state: &State, rules: &BettingRules) -> Result<Vec<(String, State)>> {
    if closed(state) {
        return Ok(Vec::new());
    }
    if state.phase == Phase::Chance {
        (0..52)
            .filter(|card| !state.board.contains(card))
            .map(|card| {
                Ok((
                    format!("card:{card}"),
                    state.deal(card, rules).map_err(|e| e.to_string())?,
                ))
            })
            .collect()
    } else {
        state
            .actions(rules)
            .into_iter()
            .map(|action| {
                let next = state.play(&action.id, rules).map_err(|e| e.to_string())?;
                Ok((action.id, next))
            })
            .collect()
    }
}

fn same_state(a: &State, b: &State) -> bool {
    a.board == b.board
        && a.pot_before_street == b.pot_before_street
        && a.stacks == b.stacks
        && a.street_bets == b.street_bets
        && a.to_act == b.to_act
        && a.acted == b.acted
        && a.last_full_raise == b.last_full_raise
        && a.raises == b.raises
        && a.phase == b.phase
        && a.winner == b.winner
}

fn validate_rows(count: usize, width: usize, rows: &[f64]) -> Result<f64> {
    if width == 0 || count * width != rows.len() {
        return Err("frozen decision rows do not cover every action and private hand".into());
    }
    let mut residual = 0.0f64;
    for row in rows.chunks_exact(width) {
        if row
            .iter()
            .any(|p| !p.is_finite() || !(0.0..=1.0).contains(p))
        {
            return Err("nonfinite or invalid frozen probability".into());
        }
        residual = residual.max((row.iter().sum::<f64>() - 1.0).abs());
    }
    if residual > 1e-12 {
        return Err("unnormalized frozen probability row".into());
    }
    Ok(residual)
}

fn hash_path(out: &mut Sha256, path: &[String]) {
    out.update((path.len() as u64).to_le_bytes());
    for event in path {
        out.update((event.len() as u64).to_le_bytes());
        out.update(event.as_bytes());
    }
}

fn hash_values(out: &mut Sha256, values: &[f64]) {
    out.update((values.len() as u64).to_le_bytes());
    for value in values {
        out.update(value.to_bits().to_le_bytes());
    }
}

struct Fingerprint {
    digest: Sha256,
    decision_histories: usize,
    rows: usize,
    probability_residual: f64,
}

impl Fingerprint {
    fn new(domain: &[u8]) -> Self {
        let mut digest = Sha256::new();
        digest.update(domain);
        Self {
            digest,
            decision_histories: 0,
            rows: 0,
            probability_residual: 0.0,
        }
    }

    fn decision(
        &mut self,
        path: &[String],
        seat: usize,
        hands: usize,
        width: usize,
        policy: &[f64],
    ) -> Result<()> {
        self.probability_residual = self
            .probability_residual
            .max(validate_rows(hands, width, policy)?);
        self.decision_histories += 1;
        self.rows += hands;
        self.digest.update([0, seat as u8]);
        hash_path(&mut self.digest, path);
        hash_values(&mut self.digest, policy);
        Ok(())
    }
}

struct CutReceipt {
    values: Values,
    policy_digest: [u8; 32],
    input_digest: [u8; 32],
    decision_histories: usize,
    rows: usize,
    probability_residual: f64,
}

#[derive(Default)]
struct Safety {
    checked_hands: usize,
    zero_own_reach_hands: usize,
    zero_compatible_mass_hands: usize,
    hands_above_limit: usize,
    seat_cut_limit_hits: usize,
    worst_excess_bb: f64,
}

#[derive(Default)]
struct Gadgets {
    seen: BTreeSet<(usize, usize)>,
    worst_error_bb: f64,
    limit_hits: usize,
    max_conservation_residual_bb: f64,
    max_native_value_difference_bb: f64,
}

pub struct Audit<'a> {
    recipe: &'a Recipe,
    kernel: Pairwise,
    records: BTreeMap<&'a [String], &'a Record>,
    cuts: BTreeMap<usize, CutReceipt>,
    safety: Safety,
    gadgets: Gadgets,
    max_cut_conservation_residual_bb: f64,
    max_cut_native_value_difference_bb: f64,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
pub struct RecoveryAuditReport {
    pub profile_value_bb: [f64; 2],
    pub best_response_value_bb: [f64; 2],
    pub response_gain_bb: [f64; 2],
    pub nash_conv_bb: f64,
    pub exploitability_bb: f64,
    pub conservation_residual_bb: f64,
    pub worst_cut_conservation_residual_bb: f64,
    pub worst_gadget_conservation_residual_bb: f64,
    pub probability_residual: f64,
    pub max_root_native_value_difference_bb: f64,
    pub max_cut_native_value_difference_bb: f64,
    pub max_gadget_native_value_difference_bb: f64,
    pub compatible_private_deals: usize,
    pub decision_histories: usize,
    pub private_policy_rows: usize,
    pub cuts_verified: usize,
    pub gadgets_verified: usize,
    pub checked_protected_hands: usize,
    pub checked_zero_own_reach_hands: usize,
    pub zero_compatible_mass_hands: usize,
    pub cfv_limit_hits: usize,
    pub cfv_hands_above_limit: usize,
    pub worst_cfv_excess_bb: f64,
    pub gadget_limit_hits: usize,
    pub worst_gadget_error_bb: f64,
    pub nash_pass: bool,
    pub cfv_safety_pass: bool,
    pub gadget_safety_pass: bool,
    pub combined_pass: bool,
    pub boundary_input_fingerprint: String,
    pub complete_strategy_fingerprint: String,
}

impl<'a> Audit<'a> {
    pub fn new(recipe: &'a Recipe) -> Result<Self> {
        let game = recipe.game.clone().validate().map_err(|e| e.to_string())?;
        let records: BTreeMap<_, _> = recipe
            .rows
            .iter()
            .map(|row| (row.path.as_slice(), row))
            .collect();
        if records.len() != recipe.rows.len() {
            return Err("duplicate public histories in the frozen recipe".into());
        }
        Ok(Self {
            recipe,
            kernel: Pairwise::new(game)?,
            records,
            cuts: BTreeMap::new(),
            safety: Safety::default(),
            gadgets: Gadgets::default(),
            max_cut_conservation_residual_bb: 0.0,
            max_cut_native_value_difference_bb: 0.0,
        })
    }

    fn is_boundary(&self, state: &State) -> bool {
        if self.recipe.options.cut_before_river {
            state.board.len() == 4 && state.phase == Phase::Chance && !state.stacks.contains(&0)
        } else {
            state.board.len() == 5 && state.phase == Phase::Decision
        }
    }

    fn boundary(&self, path: &[String]) -> Result<(State, Reaches, &'a Record)> {
        let rules = &self.kernel.game.spec.betting;
        let mut state = self.kernel.game.root();
        let mut reach = self.kernel.root_reach;
        for (depth, event) in path.iter().enumerate() {
            if self.is_boundary(&state) || closed(&state) {
                return Err("cut observation extends beyond its original-game boundary".into());
            }
            let next = edges(&state, rules)?;
            let action = next
                .iter()
                .position(|(id, _)| id == event)
                .ok_or("cut path contains an illegal event")?;
            if let Some(p) = state.to_act.map(usize::from) {
                let rows = self
                    .records
                    .get(&path[..depth])
                    .and_then(|r| r.policy.as_ref())
                    .ok_or("cut path lacks a frozen trunk policy")?;
                validate_rows(self.kernel.counts[p], next.len(), rows)?;
                for h in 0..self.kernel.counts[p] {
                    reach[p][h] *= rows[h * next.len() + action];
                }
            }
            state = next.into_iter().nth(action).unwrap().1;
        }
        let record = *self.records.get(path).ok_or("unknown recovery cut")?;
        if !self.is_boundary(&state) || record.cfv.is_none() || record.policy.is_some() {
            return Err("frozen recovery cut is absent or incorrectly typed".into());
        }
        Ok((state, reach, record))
    }

    fn actual(
        &self,
        tree: &Tree,
        state: State,
        reach: &Reaches,
        node_id: usize,
        path: &mut Vec<String>,
        hash: &mut Fingerprint,
    ) -> Result<Values> {
        let (actual, actual_path, children, rows) = tree.audit_node(node_id);
        if !same_state(actual, &state) || actual_path != path.as_slice() {
            return Err("actual recovered row does not match independent public replay".into());
        }
        let next = edges(&state, &self.kernel.game.spec.betting)?;
        if next.len() != children.len() {
            return Err("a recovered tree omitted or added an original-game event".into());
        }
        match (state.to_act.map(usize::from), rows.as_deref()) {
            (Some(p), Some(policy)) => {
                hash.decision(path, p, self.kernel.counts[p], next.len(), policy)?
            }
            (None, None) => {}
            _ => {
                return Err("recovered tree policy does not match the expected public actor".into())
            }
        }
        self.kernel.backup(
            &state,
            reach,
            rows.as_deref(),
            next,
            |a, event, child, r| {
                path.push(event.to_owned());
                let result = self.actual(tree, child, r, children[a], path, hash);
                path.pop();
                result
            },
        )
    }

    pub fn observe_cut(
        &mut self,
        path: &[String],
        native_reach: &Reaches,
        native_summary: &Vectors,
        actual: &Tree,
        native: &NativeValues,
    ) -> Result<()> {
        let (state, reach, record) = self.boundary(path)?;
        let summary = record.cfv.as_ref().unwrap();
        if self.cuts.contains_key(&record.id)
            || !same_values(reach.iter().flatten(), native_reach.iter().flatten())
            || !same_values(summary.iter().flatten(), native_summary.iter().flatten())
            || summary.each_ref().map(Vec::len) != self.kernel.counts
            || native_summary.each_ref().map(Vec::len) != self.kernel.counts
            || summary.iter().flatten().any(|v| !v.is_finite())
        {
            return Err("cut observer duplicated or changed a frozen boundary input".into());
        }

        let mut policy = Fingerprint::new(b"cfrd-cut-policy-v1");
        let values = self.actual(
            actual,
            state.clone(),
            &reach,
            0,
            &mut Vec::new(),
            &mut policy,
        )?;
        self.max_cut_native_value_difference_bb = self
            .max_cut_native_value_difference_bb
            .max(values.compare(native)?);
        self.max_cut_conservation_residual_bb = self
            .max_cut_conservation_residual_bb
            .max(values.conservation(&reach));

        let mass = self.kernel.masses(&state.board, &self.kernel.root_reach);
        for p in 0..2 {
            let mut missed = false;
            for h in 0..self.kernel.counts[p] {
                if mass[p][h] > 0.0 {
                    self.safety.checked_hands += 1;
                    self.safety.zero_own_reach_hands += usize::from(reach[p][h] == 0.0);
                    let excess = (values.best[p][h] - summary[p][h]).max(0.0) / mass[p][h];
                    self.safety.worst_excess_bb = self.safety.worst_excess_bb.max(excess);
                    if excess > self.recipe.options.recovery_error_bb {
                        self.safety.hands_above_limit += 1;
                        missed = true;
                    }
                } else {
                    if values.best[p][h].abs().max(summary[p][h].abs()) > 1e-10 {
                        return Err("structurally impossible hand carries safety value".into());
                    }
                    self.safety.zero_compatible_mass_hands += 1;
                }
            }
            self.safety.seat_cut_limit_hits += usize::from(missed);
        }

        let mut input = Sha256::new();
        input.update(b"cfrd-cut-input-v1");
        hash_path(&mut input, path);
        input.update(&state.board);
        for p in 0..2 {
            hash_values(&mut input, &reach[p][..self.kernel.counts[p]]);
            hash_values(&mut input, &summary[p]);
        }
        self.cuts.insert(
            record.id,
            CutReceipt {
                values,
                policy_digest: policy.digest.finalize().into(),
                input_digest: input.finalize().into(),
                decision_histories: policy.decision_histories,
                rows: policy.rows,
                probability_residual: policy.probability_residual,
            },
        );
        Ok(())
    }

    pub fn observe_gadget(
        &mut self,
        path: &[String],
        protected: usize,
        native_reach: &Reaches,
        native_summary: &[f64],
        take_follow: &[f64],
        actual: &Tree,
        native: &NativeValues,
    ) -> Result<()> {
        if protected > 1 {
            return Err("invalid protected seat".into());
        }
        let (state, mut reach, record) = self.boundary(path)?;
        reach[protected] = self.kernel.root_reach[protected];
        let summary = &record.cfv.as_ref().unwrap()[protected];
        let hands = self.kernel.counts[protected];
        validate_rows(hands, 2, take_follow)?;
        if !same_values(reach.iter().flatten(), native_reach.iter().flatten())
            || !same_values(summary.iter(), native_summary.iter())
            || summary.len() != hands
            || summary.iter().any(|v| !v.is_finite())
            || !self.gadgets.seen.insert((record.id, protected))
        {
            return Err(
                "gadget observer duplicated or changed frozen boundary inputs or the Follow row"
                    .into(),
            );
        }

        let mut following = reach;
        for (weight, row) in following[protected]
            .iter_mut()
            .zip(take_follow.chunks_exact(2))
        {
            *weight *= row[1];
        }
        let mut values = self.actual(
            actual,
            state.clone(),
            &following,
            0,
            &mut Vec::new(),
            &mut Fingerprint::new(b"cfrd-gadget-child-policy-v1"),
        )?;

        let mass = self.kernel.masses(&state.board, &reach);
        let public = mask(&state.board);
        let fraction = self.kernel.fraction(&state.board);
        let other = 1 - protected;
        for pair in &self.kernel.pairs {
            if pair.blockers & public != 0 {
                continue;
            }
            let h = pair.hands[protected];
            let k = pair.hands[other];
            if mass[protected][h] > 0.0 {
                let take = pair.prior
                    * fraction
                    * reach[protected][h]
                    * take_follow[2 * h]
                    * (-summary[h] / mass[protected][h]);
                values.profile[other][k] += take;
                values.best[other][k] += take;
            }
        }
        for h in 0..hands {
            if mass[protected][h] == 0.0 && summary[h].abs() > 1e-10 {
                return Err("gadget Take value has no compatible opponent reach".into());
            }
            values.profile[protected][h] = take_follow[2 * h + 1] * values.profile[protected][h]
                + take_follow[2 * h] * summary[h];
            values.best[protected][h] = values.best[protected][h].max(summary[h]);
        }
        self.gadgets.max_native_value_difference_bb = self
            .gadgets
            .max_native_value_difference_bb
            .max(values.compare(native)?);
        self.gadgets.max_conservation_residual_bb = self
            .gadgets
            .max_conservation_residual_bb
            .max(values.conservation(&reach));

        let root_mass = self.kernel.masses(&state.board, &self.kernel.root_reach);
        let mut worst = 0.0f64;
        for p in 0..2 {
            for h in 0..self.kernel.counts[p] {
                if root_mass[p][h] > 0.0 {
                    worst = worst
                        .max((values.best[p][h] - values.profile[p][h]).max(0.0) / root_mass[p][h]);
                }
            }
        }
        self.gadgets.limit_hits += usize::from(worst > self.recipe.options.recovery_error_bb);
        self.gadgets.worst_error_bb = self.gadgets.worst_error_bb.max(worst);
        Ok(())
    }

    fn trunk(
        &self,
        state: State,
        reach: &Reaches,
        path: &mut Vec<String>,
        policy: &mut Fingerprint,
        input: &mut Sha256,
        visited: &mut usize,
    ) -> Result<Values> {
        if self.is_boundary(&state) {
            let record = self
                .records
                .get(path.as_slice())
                .ok_or("recipe omitted an original-game cut")?;
            let cut = self
                .cuts
                .get(&record.id)
                .ok_or("missing actual recovered policy for original-game cut")?;
            *visited += 1;
            policy.digest.update([1]);
            hash_path(&mut policy.digest, path);
            policy.digest.update(cut.policy_digest);
            policy.decision_histories += cut.decision_histories;
            policy.rows += cut.rows;
            policy.probability_residual = policy.probability_residual.max(cut.probability_residual);
            input.update(cut.input_digest);
            return Ok(Values {
                profile: cut.values.profile,
                best: cut.values.best,
            });
        }
        let next = edges(&state, &self.kernel.game.spec.betting)?;
        let rows = if let Some(p) = state.to_act.map(usize::from) {
            let record = self
                .records
                .get(path.as_slice())
                .ok_or("recipe omitted an original-game decision")?;
            let rows = record
                .policy
                .as_deref()
                .filter(|_| record.cfv.is_none())
                .ok_or("invalid original-game decision record")?;
            policy.decision(path, p, self.kernel.counts[p], next.len(), rows)?;
            *visited += 1;
            Some(rows)
        } else {
            None
        };
        self.kernel
            .backup(&state, reach, rows, next, |_, event, child, r| {
                path.push(event.to_owned());
                let result = self.trunk(child, r, path, policy, input, visited);
                path.pop();
                result
            })
    }

    pub fn finish(&self, native: &NativeValues) -> Result<RecoveryAuditReport> {
        let mut policy = Fingerprint::new(b"complete-cfrd-policy-v1");
        policy.digest.update(self.kernel.game.key.as_bytes());
        let mut input = Sha256::new();
        input.update(b"cfrd-boundary-inputs-v1");
        input.update(self.kernel.game.key.as_bytes());
        let mut visited = 0;
        let values = self.trunk(
            self.kernel.game.root(),
            &self.kernel.root_reach,
            &mut Vec::new(),
            &mut policy,
            &mut input,
            &mut visited,
        )?;
        if visited != self.recipe.rows.len() {
            return Err(
                "frozen recipe contains unreachable records or incomplete actual coverage".into(),
            );
        }
        let root_difference = values.compare(native)?;
        let conservation = values.conservation(&self.kernel.root_reach);
        let half_pot = self.kernel.pot / 2.0;
        let profile_value_bb = values
            .profile
            .map(|seat| seat.iter().sum::<f64>() + half_pot);
        let best_response_value_bb = values.best.map(|seat| seat.iter().sum::<f64>() + half_pot);
        let response_gain_bb =
            std::array::from_fn(|p| best_response_value_bb[p] - profile_value_bb[p]);
        let checking_tolerance = 1e-10;
        let parity_pass = root_difference <= checking_tolerance
            && self.max_cut_native_value_difference_bb <= checking_tolerance
            && self.gadgets.max_native_value_difference_bb <= checking_tolerance;
        let conservation_pass = conservation <= checking_tolerance
            && self.max_cut_conservation_residual_bb <= checking_tolerance
            && self.gadgets.max_conservation_residual_bb <= checking_tolerance;
        let nonnegative = response_gain_bb.iter().all(|g| *g >= -checking_tolerance);
        let response_gain_bb = response_gain_bb.map(|g| g.max(0.0));
        let nash_conv_bb = response_gain_bb.iter().sum::<f64>();
        let nash_pass = nonnegative && nash_conv_bb <= 0.005 * self.kernel.pot;
        let cfv_safety_pass = self.safety.seat_cut_limit_hits == 0;
        let gadget_safety_pass =
            self.gadgets.seen.len() == self.cuts.len() * 2 && self.gadgets.limit_hits == 0;
        Ok(RecoveryAuditReport {
            profile_value_bb,
            best_response_value_bb,
            response_gain_bb,
            nash_conv_bb,
            exploitability_bb: nash_conv_bb / 2.0,
            conservation_residual_bb: conservation,
            worst_cut_conservation_residual_bb: self.max_cut_conservation_residual_bb,
            worst_gadget_conservation_residual_bb: self.gadgets.max_conservation_residual_bb,
            probability_residual: policy.probability_residual,
            max_root_native_value_difference_bb: root_difference,
            max_cut_native_value_difference_bb: self.max_cut_native_value_difference_bb,
            max_gadget_native_value_difference_bb: self.gadgets.max_native_value_difference_bb,
            compatible_private_deals: self.kernel.pairs.len(),
            decision_histories: policy.decision_histories,
            private_policy_rows: policy.rows,
            cuts_verified: self.cuts.len(),
            gadgets_verified: self.gadgets.seen.len(),
            checked_protected_hands: self.safety.checked_hands,
            checked_zero_own_reach_hands: self.safety.zero_own_reach_hands,
            zero_compatible_mass_hands: self.safety.zero_compatible_mass_hands,
            cfv_limit_hits: self.safety.seat_cut_limit_hits,
            cfv_hands_above_limit: self.safety.hands_above_limit,
            worst_cfv_excess_bb: self.safety.worst_excess_bb,
            gadget_limit_hits: self.gadgets.limit_hits,
            worst_gadget_error_bb: self.gadgets.worst_error_bb,
            nash_pass,
            cfv_safety_pass,
            gadget_safety_pass,
            combined_pass: nash_pass
                && cfv_safety_pass
                && gadget_safety_pass
                && parity_pass
                && conservation_pass,
            boundary_input_fingerprint: format!("{:x}", input.finalize()),
            complete_strategy_fingerprint: format!("{:x}", policy.digest.finalize()),
        })
    }
}

fn same_values<'a, 'b>(
    mut first: impl Iterator<Item = &'a f64>,
    mut second: impl Iterator<Item = &'b f64>,
) -> bool {
    loop {
        match (first.next(), second.next()) {
            (Some(a), Some(b)) if a.to_bits() == b.to_bits() => {}
            (None, None) => return true,
            _ => return false,
        }
    }
}
