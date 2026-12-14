//! River-only training workspace. Public chance and the trunk keep separate
//! ordered nodes. Reuse checked values only for bit-identical child inputs.
use super::super::{Context, Options, Reaches, Tree, Values};
use super::{small_lp::Basis, solve_compiled, Form, Workspace};
use postflop_core::rules::{Phase, State};
use std::{mem::size_of, time::Instant};

pub const CACHE_BUDGET_BYTES: usize = 2 * 1024 * 1024;
const MAX_GEOMETRIES: usize = 32;
const PAYOFF_SLOTS: usize = 4096;

#[derive(PartialEq, Eq)]
struct RiverGeometry {
    pot_before_street: u64,
    stacks: [u64; 2],
    street_bets: [u64; 2],
    to_act: Option<u8>,
    acted: [bool; 2],
    last_full_raise: u64,
    raises: u16,
}
impl RiverGeometry {
    fn new(state: &State) -> Option<Self> {
        (state.board.len() == 5 && state.phase == Phase::Decision && state.winner.is_none())
            .then_some(Self {
                pot_before_street: state.pot_before_street,
                stacks: state.stacks,
                street_bets: state.street_bets,
                to_act: state.to_act,
                acted: state.acted,
                last_full_raise: state.last_full_raise,
                raises: state.raises,
            })
    }
}

// The compiled geometry fixes every action, sequence and hand index. The
// remaining inputs are both players' reaches and ALL weighted terminal rows,
// including blocked deals and hands with zero reach. Never key on the joint
// LP matrix alone: zero own reach can hide different counterfactual values.
struct CheckedChild {
    reach: [[u64; 8]; 2],
    payoffs: Box<[u64]>,
    result: Option<(Values, usize)>,
}

fn payoff_bits<'a>(tree: &'a Tree, form: &'a Form) -> impl Iterator<Item = u64> + 'a {
    form.terminals
        .iter()
        .flat_map(|(_, id)| tree.nodes[*id].leaf.iter().map(|v| v.to_bits()))
}

struct Compiled {
    key: RiverGeometry,
    tree: Tree,
    form: Form,
    workspace: Workspace,
    basis: Option<Box<Basis>>,
    checked: Box<[CheckedChild]>,
    next: usize,
}
impl Compiled {
    fn solve(
        &mut self,
        ctx: &mut Context,
        reach: &Reaches,
        options: &Options,
    ) -> (Values, f64, u32) {
        let mark = Instant::now();
        let bits = reach.map(|seat| seat.map(f64::to_bits));
        let accepted = ctx.lp_successes;
        let mut solved_pivots = None;
        let result = self
            .tree
            .solve_child_with(ctx, reach, options, |tree, ctx, reach| {
                for slot in &self.checked {
                    if let Some((values, pivots)) = &slot.result {
                        if slot.reach == bits
                            && payoff_bits(tree, &self.form).eq(slot.payoffs.iter().copied())
                        {
                            ctx.sequence_stats.child_hits += 1;
                            ctx.sequence_stats.saved_pivots += *pivots as u64;
                            // solve_child_with still checks actual compatible
                            // mass, finite values and the current child gate.
                            return Ok((values.clone(), 0));
                        }
                    }
                }
                let skipped = ctx.sequence_stats.basis_saved_pivots;
                let solved = solve_compiled(
                    tree,
                    ctx,
                    reach,
                    &self.form,
                    &mut self.workspace,
                    self.basis.as_deref_mut().map(|basis| (basis, options)),
                )?;
                // A later exact child hit also avoids the invariant prefix.
                solved_pivots =
                    Some(solved.1 + (ctx.sequence_stats.basis_saved_pivots - skipped) as usize);
                Ok(solved)
            });
        let fallback = self.tree.updates != 0;
        if let Some(pivots) =
            solved_pivots.filter(|_| ctx.lp_successes > accepted && !self.checked.is_empty())
        {
            let slot = &mut self.checked[self.next];
            slot.reach = bits;
            for (dst, src) in slot
                .payoffs
                .iter_mut()
                .zip(payoff_bits(&self.tree, &self.form))
            {
                *dst = src;
            }
            slot.result = Some((result.0.clone(), pivots));
            self.next = (self.next + 1) % self.checked.len();
        }
        self.tree.updates = 0;
        for node in &mut self.tree.nodes {
            if let Some(bank) = &mut node.bank {
                bank.frozen = Vec::new();
                if fallback {
                    bank.regret.fill(0.0);
                    bank.average.fill(0.0);
                }
            }
        }
        ctx.child_solve_ns += mark.elapsed().as_nanos();
        result
    }

    fn heap_bytes(&self) -> usize {
        let tree = &self.tree;
        let mut bytes = vec_bytes(&tree.nodes) + tree.game_key.capacity();
        for node in &tree.nodes {
            bytes +=
                vec_bytes(&node.state.board) + vec_bytes(&node.children) + vec_bytes(&node.leaf);
            bytes += vec_bytes(&node.path) + node.path.iter().map(String::capacity).sum::<usize>();
            if let Some(bank) = &node.bank {
                bytes += vec_bytes(&bank.regret) + vec_bytes(&bank.average);
            }
        }
        let form = &self.form;
        bytes += rows_bytes(&form.actions) + vec_bytes(&form.terminals);
        for flow in &form.flows {
            bytes += rows_bytes(&flow.rows) + vec_bytes(&flow.rhs);
        }
        for (sequences, _) in &form.terminals {
            bytes += vec_bytes(&sequences[0]) + vec_bytes(&sequences[1]);
        }
        let lp = &self.workspace;

        bytes += std::mem::size_of_val(self.checked.as_ref());
        bytes += self
            .checked
            .iter()
            .map(|entry| std::mem::size_of_val(entry.payoffs.as_ref()))
            .sum::<usize>();
        bytes + rows_bytes(&lp.a) + vec_bytes(&lp.b) + vec_bytes(&lp.c) + rows_bytes(&lp.payoff)
    }
}

fn vec_bytes<T>(values: &Vec<T>) -> usize {
    values.capacity() * size_of::<T>()
}

fn rows_bytes<T>(rows: &Vec<Vec<T>>) -> usize {
    vec_bytes(rows) + rows.iter().map(vec_bytes).sum::<usize>()
}

struct Payoffs {
    board_mask: u64,
    geometry: usize,
    terminal_weights: Box<[f64]>,
}

pub struct TrainingCache {
    reuse_children: bool,
    reuse_basis: bool,
    geometries: Vec<Compiled>,
    payoffs: Box<[Option<Payoffs>]>,
    bytes: usize,
}
impl TrainingCache {
    pub fn new(reuse_children: bool, reuse_basis: bool) -> Self {
        let geometries = Vec::with_capacity(MAX_GEOMETRIES);
        let payoffs: Box<[Option<Payoffs>]> =
            std::iter::repeat_with(|| None).take(PAYOFF_SLOTS).collect();
        let bytes = vec_bytes(&geometries) + std::mem::size_of_val(payoffs.as_ref());
        Self {
            reuse_children,
            reuse_basis,
            geometries,
            payoffs,
            bytes,
        }
    }

    fn child(
        &mut self,
        ctx: &mut Context,
        state: State,
        reach: &Reaches,
        options: &Options,
    ) -> (Values, f64, u32) {
        let mark = Instant::now();
        let Some(key) = RiverGeometry::new(&state) else {
            let tree = Tree::build(ctx, state, false);
            return uncached(ctx, tree, reach, options, mark);
        };
        let (index, fresh) =
            if let Some(index) = self.geometries.iter().position(|entry| entry.key == key) {
                ctx.sequence_stats.geometry_hits += 1;
                (index, false)
            } else {
                ctx.sequence_stats.geometry_misses += 1;
                let tree = Tree::build(ctx, state.clone(), false);
                if self.geometries.len() == MAX_GEOMETRIES {
                    return uncached(ctx, tree, reach, options, mark);
                }
                ctx.child_build_ns += mark.elapsed().as_nanos();
                let assemble = Instant::now();
                let Ok(form) = Form::build(&tree, ctx) else {
                    let nanos = assemble.elapsed().as_nanos();
                    ctx.sequence_stats.assembly_ns += nanos;
                    ctx.child_solve_ns += nanos;
                    return uncached(ctx, tree, reach, options, Instant::now());
                };
                let workspace = Workspace::new(&form);
                let count = form.terminals.len() * ctx.n[0] * ctx.n[1];
                let slots = if self.reuse_children {
                    (64 * 1024 / (size_of::<CheckedChild>() + count * size_of::<u64>())).min(8)
                } else {
                    0
                };
                let checked = (0..slots)
                    .map(|_| CheckedChild {
                        reach: [[0; 8]; 2],
                        payoffs: vec![0; count].into_boxed_slice(),
                        result: None,
                    })
                    .collect();
                let mut entry = Compiled {
                    key,
                    tree,
                    form,
                    workspace,
                    basis: None,
                    checked,
                    next: 0,
                };
                let mut bytes = entry.heap_bytes();
                let available = CACHE_BUDGET_BYTES - self.bytes;
                if self.reuse_basis && bytes < available {
                    let w = &entry.workspace;
                    // Before any private action sequence appears in a terminal,
                    // its payoff column is zero for every board and reach.
                    let leading = entry
                        .form
                        .terminals
                        .iter()
                        .flat_map(|(seq, _)| seq[0].iter().copied())
                        .min()
                        .unwrap_or(0);
                    if let Some(basis) =
                        Basis::new(&w.a, &w.b, &w.c, w.dual_start, leading, available - bytes)
                    {
                        ctx.sequence_stats.basis_build_pivots += basis.pivots() as u64;
                        let extra = size_of::<Basis>() + basis.heap_bytes();
                        if extra <= available - bytes {
                            bytes += extra;
                            entry.basis = Some(Box::new(basis));
                        }
                    }
                }
                let nanos = assemble.elapsed().as_nanos();
                ctx.sequence_stats.assembly_ns += nanos;
                ctx.child_solve_ns += nanos;
                if bytes > CACHE_BUDGET_BYTES - self.bytes {
                    ctx.max_live_child_nodes = ctx.max_live_child_nodes.max(entry.tree.nodes());
                    return entry.solve(ctx, reach, options);
                }
                self.bytes += bytes;
                self.geometries.push(entry);
                (self.geometries.len() - 1, true)
            };
        let load = if fresh { Instant::now() } else { mark };
        self.load_payoffs(ctx, index, &state.board, fresh);
        ctx.child_build_ns += load.elapsed().as_nanos();
        ctx.sequence_stats.retained_bytes = self.bytes;
        ctx.sequence_stats.peak_retained_bytes =
            ctx.sequence_stats.peak_retained_bytes.max(self.bytes);
        let entry = &mut self.geometries[index];
        ctx.max_live_child_nodes = ctx.max_live_child_nodes.max(entry.tree.nodes());
        entry.solve(ctx, reach, options)
    }

    fn load_payoffs(&mut self, ctx: &mut Context, index: usize, board: &[u8], fresh: bool) {
        let entry = &mut self.geometries[index];
        if !fresh {
            // Keep ordered public arrivals in the scratch tree even when two
            // orders share the terminal board set and exact payoff kernel.
            for node in &mut entry.tree.nodes {
                node.state.board.copy_from_slice(board);
            }
        }
        let board_mask = board.iter().fold(0, |mask, card| mask | 1u64 << *card);
        let mut hash = board_mask ^ (index as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
        hash = (hash ^ (hash >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        hash = (hash ^ (hash >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        let slot = &mut self.payoffs[(hash ^ (hash >> 31)) as usize % PAYOFF_SLOTS];
        let pair_count = ctx.n[0] * ctx.n[1];
        if let Some(cached) = slot
            .as_ref()
            .filter(|p| p.board_mask == board_mask && p.geometry == index)
        {
            ctx.sequence_stats.payoff_hits += 1;
            for ((_, id), row) in entry
                .form
                .terminals
                .iter()
                .zip(cached.terminal_weights.chunks_exact(pair_count))
            {
                entry.tree.nodes[*id].leaf.copy_from_slice(row);
            }
            return;
        }
        ctx.sequence_stats.payoff_misses += 1;
        if !fresh {
            for (_, id) in &entry.form.terminals {
                let node = &mut entry.tree.nodes[*id];
                node.leaf.copy_from_slice(&ctx.leaf(&node.state));
            }
        }
        let old_bytes = slot
            .as_ref()
            .map_or(0, |p| std::mem::size_of_val(p.terminal_weights.as_ref()));
        let count = pair_count * entry.form.terminals.len();
        let bytes = count * size_of::<f64>();
        if bytes <= CACHE_BUDGET_BYTES - (self.bytes - old_bytes) {
            *slot = None;
            self.bytes -= old_bytes;
            let mut kernel = Vec::with_capacity(count);
            for (_, id) in &entry.form.terminals {
                kernel.extend_from_slice(&entry.tree.nodes[*id].leaf);
            }
            *slot = Some(Payoffs {
                board_mask,
                geometry: index,
                terminal_weights: kernel.into_boxed_slice(),
            });
            self.bytes += bytes;
        }
    }
}

pub fn training_child(
    ctx: &mut Context,
    state: State,
    reach: &Reaches,
    options: &Options,
) -> (Values, f64, u32) {
    let mut cache = ctx
        .sequence_training
        .take()
        .expect("training cache is enabled");
    let result = cache.child(ctx, state, reach, options);
    ctx.sequence_training = Some(cache);
    result
}

fn uncached(
    ctx: &mut Context,
    mut tree: Tree,
    reach: &Reaches,
    options: &Options,
    build: Instant,
) -> (Values, f64, u32) {
    ctx.child_build_ns += build.elapsed().as_nanos();
    ctx.max_live_child_nodes = ctx.max_live_child_nodes.max(tree.nodes());
    let mark = Instant::now();
    let result = tree.solve_child(ctx, reach, options);
    ctx.child_solve_ns += mark.elapsed().as_nanos();
    result
}

#[cfg(test)]
mod tests {
    use super::super::super::{specification, ChildSolver};
    use super::*;

    #[test]
    fn compiled_child_recomputes_changed_reaches_and_preserves_ordered_board() {
        let spec = specification("flop-fresh-high");
        let mut cached = Context::new(spec.clone());
        cached.enable_sequence_cache(true);
        let mut control = Context::new(spec);
        let options = Options {
            child_solver: ChildSolver::SequenceForm,
            ..Options::default()
        };
        let root_for = |ctx: &Context, cards: [u8; 2]| {
            let rules = &ctx.game.spec.betting;
            cards.into_iter().fold(ctx.game.root(), |state, card| {
                state
                    .play("check", rules)
                    .unwrap()
                    .play("check", rules)
                    .unwrap()
                    .deal(card, rules)
                    .unwrap()
            })
        };
        for (cards, reaches, hit) in [
            ([24, 28], [[1.0, 1.0], [1.0, 1.0]], false),
            ([28, 24], [[1.0, 1.0], [1.0, 1.0]], true),
            ([28, 24], [[0.0, 1.0], [0.2, 0.8]], false),
            ([24, 28], [[1e-300, 0.1], [1.0, 0.0]], false),
            // With zero joint reach the LP matrix alone is identical, but
            // blocking different private cards still changes terminal rows.
            ([24, 33], [[0.0, 0.0], [1.0, 1.0]], false),
            ([46, 33], [[0.0, 0.0], [1.0, 1.0]], false),
        ] {
            let mut reach = cached.reach();
            for p in 0..2 {
                reach[p][..2].copy_from_slice(&reaches[p]);
            }
            let state = root_for(&cached, cards);
            let expected_board = state.board.clone();
            let before = cached.sequence_stats.child_hits;
            let (fast, error, updates) =
                training_child(&mut cached, state.clone(), &reach, &options);
            assert_eq!(cached.sequence_stats.child_hits - before, u64::from(hit));
            let mut legacy = Tree::build(&mut control, state, false);
            let (slow, legacy_error, legacy_updates) =
                legacy.solve_child(&mut control, &reach, &options);
            assert_eq!(
                fast.profile.map(|row| row.map(f64::to_bits)),
                slow.profile.map(|row| row.map(f64::to_bits))
            );
            assert_eq!(
                fast.best.map(|row| row.map(f64::to_bits)),
                slow.best.map(|row| row.map(f64::to_bits))
            );
            assert_eq!(
                (error.to_bits(), updates),
                (legacy_error.to_bits(), legacy_updates)
            );
            let table = cached.sequence_training.as_ref().unwrap();
            assert_eq!(
                table.geometries[0].tree.nodes[0].state.board,
                expected_board
            );
            assert!(table.bytes <= CACHE_BUDGET_BYTES);
        }
        assert_eq!(cached.sequence_stats.geometry_hits, 5);
        assert_eq!(cached.sequence_stats.payoff_hits, 3);
        assert_eq!(cached.lp_successes, control.lp_successes);
        assert_eq!(cached.lp_fallbacks, control.lp_fallbacks);
        assert_eq!(
            cached.lp_pivots + cached.sequence_stats.saved_pivots,
            control.lp_pivots
        );
    }

    #[test]
    fn compiled_training_keeps_exact_frozen_recipe() {
        let spec = specification("turn-dry");
        let options = Options {
            child_solver: ChildSolver::SequenceForm,
            trunk_updates: 3,
            ..Options::default()
        };
        let train = |use_cache, reuse_basis| {
            let mut ctx = Context::new(spec.clone());
            if reuse_basis {
                ctx.enable_basis_cache(true);
            } else if use_cache {
                ctx.enable_sequence_cache(true);
            }
            let root = ctx.game.root();
            let mut tree = Tree::build(&mut ctx, root, true);
            tree.train(&mut ctx, &options, options.trunk_updates);
            assert_eq!(ctx.sequence_stats.geometry_hits > 0, use_cache);
            let recipe = tree.freeze(spec.clone(), options.clone());
            assert_eq!(ctx.sequence_stats.child_hits > 0, use_cache);
            (
                serde_json::to_vec(&recipe).unwrap(),
                ctx.lp_pivots
                    + ctx.sequence_stats.saved_pivots
                    + ctx.sequence_stats.basis_saved_pivots,
            )
        };
        let control = train(false, false);
        assert_eq!(control, train(true, false));
        assert_eq!(control, train(true, true));
    }

    #[test]
    fn checked_basis_restarts_cold_before_falling_back() {
        let mut ctx = Context::new(specification("turn-dry"));
        ctx.enable_basis_cache(false);
        let rules = &ctx.game.spec.betting;
        let state = ctx
            .game
            .root()
            .play("check", rules)
            .unwrap()
            .play("check", rules)
            .unwrap()
            .deal(28, rules)
            .unwrap();
        let reach = ctx.reach();
        let mut options = Options {
            child_solver: ChildSolver::SequenceForm,
            child_max_updates: 1,
            ..Options::default()
        };
        let initial = training_child(&mut ctx, state.clone(), &reach, &options);
        assert_eq!(initial.2, 0);
        assert_eq!(ctx.sequence_stats.basis_attempts, 1);
        let pivots = ctx.lp_pivots;

        let warm = training_child(&mut ctx, state.clone(), &reach, &options);
        assert_eq!(warm.2, 0);
        assert_eq!(ctx.sequence_stats.basis_hits, 2);
        assert_eq!(ctx.lp_pivots, 2 * pivots);
        assert!(ctx.sequence_stats.basis_saved_pivots > 0);

        // Force the child quality gate to reject even an optimal LP.
        options.child_error_bb = -1.0;
        let fallback = training_child(&mut ctx, state, &reach, &options);
        assert_eq!(fallback.2, 1);
        assert_eq!(ctx.sequence_stats.basis_attempts, 3);
        assert_eq!(ctx.sequence_stats.basis_hits, 2);
        assert_eq!(ctx.sequence_stats.basis_restarts, 1);
        assert_eq!(ctx.lp_fallbacks, 1);
        let cache = ctx.sequence_training.as_ref().unwrap();
        assert!(cache.geometries[0].basis.is_some());
        assert!(cache.bytes <= CACHE_BUDGET_BYTES);
    }
}
