//! River-only training workspace. Public chance and the trunk keep separate
//! ordered nodes. Reuse checked values only for bit-identical child inputs.
use super::super::{ChildSolver, Context, Options, Reaches, Tree, Values};
use super::{small_lp::Basis, solve_compiled, Form, Workspace};
use postflop_core::rules::{Phase, State};
use std::{
    mem::{size_of, size_of_val},
    time::Instant,
};

pub const CACHE_BUDGET_BYTES: usize = 2 * 1024 * 1024;
const MAX_GEOMETRIES: usize = 32;
const CARDS: usize = 52;
const BOARD_SLOTS: usize = CARDS * CARDS;
const CHECKED_PER_CLASS: usize = 16;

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

// Fixed root weights and chance divisors leave four possibilities per private
// pair: blocked (or zero pair weight), loss, tie and win. Two bits per pair
// identify all weighted terminal rows for a given betting geometry, including
// folds, odd chips and counterfactual values at zero own reach.
struct PayoffClass {
    outcomes: [u64; 2],
    masses: Reaches,
}

struct CheckedChild {
    reach: [[u64; 8]; 2],
    values: Values,
    cold_pivots: usize,
}

struct PayoffKernel {
    terminal_weights: Box<[f64]>,
    checked: Vec<CheckedChild>,
    next: usize,
    recent: usize,
}
impl PayoffKernel {
    fn heap_bytes(&self) -> usize {
        size_of::<Self>() + size_of_val(self.terminal_weights.as_ref()) + vec_bytes(&self.checked)
    }

    fn clear_checked(&mut self) -> usize {
        let bytes = vec_bytes(&self.checked);
        self.checked = Vec::new();
        self.next = 0;
        self.recent = 0;
        bytes
    }

    fn get(&mut self, reach: &[[u64; 8]; 2]) -> Option<&CheckedChild> {
        let recent = self.checked.get(self.recent)?;
        if &recent.reach == reach {
            return Some(recent);
        }
        self.recent = self.checked.iter().position(|v| &v.reach == reach)?;
        self.checked.get(self.recent)
    }

    fn grow_checked(&mut self, available: usize) -> usize {
        let capacity = self.checked.capacity();
        if self.checked.len() < capacity {
            return 0;
        }
        let extra = capacity
            .max(1)
            .min(CHECKED_PER_CLASS - capacity)
            .min(available / size_of::<CheckedChild>());
        if extra == 0 {
            return 0;
        }
        // Put the oldest result first before appending to a full ring.
        self.checked.rotate_left(self.next);
        self.next = self.checked.len();
        let previous = vec_bytes(&self.checked);
        self.checked.reserve_exact(extra);
        vec_bytes(&self.checked) - previous
    }

    fn save(&mut self, child: CheckedChild) {
        let capacity = self.checked.capacity();
        if capacity == 0 {
            return;
        }
        if self.checked.len() < capacity {
            self.checked.push(child);
        } else {
            self.checked[self.next] = child;
        }
        self.recent = self.next;
        self.next += 1;
        if self.next == capacity {
            self.next = 0;
        }
    }
}

struct Compiled {
    key: RiverGeometry,
    tree: Tree,
    form: Form,
    workspace: Workspace,
    basis: Option<Box<Basis>>,
    kernels: Vec<Option<Box<PayoffKernel>>>,
}
impl Compiled {
    fn solve(
        &mut self,
        ctx: &mut Context,
        reach: &Reaches,
        options: &Options,
    ) -> ((Values, f64, u32), Option<usize>) {
        let mark = Instant::now();
        let accepted = ctx.lp_successes;
        let mut solved_pivots = None;
        let result = self
            .tree
            .solve_child_with(ctx, reach, options, |tree, ctx, reach| {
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
        self.tree.updates = 0;
        for node in &mut self.tree.nodes {
            if let Some(bank) = &mut node.bank {
                bank.frozen.clear();
                if fallback {
                    bank.regret.fill(0.0);
                    bank.average.fill(0.0);
                }
            }
        }
        ctx.child_solve_ns += mark.elapsed().as_nanos();
        (
            result,
            solved_pivots.filter(|_| ctx.lp_successes > accepted),
        )
    }

    fn heap_bytes(&self) -> usize {
        let tree = &self.tree;
        let mut bytes = vec_bytes(&tree.nodes) + tree.game_key.capacity();
        for node in &tree.nodes {
            bytes +=
                vec_bytes(&node.state.board) + vec_bytes(&node.children) + vec_bytes(&node.leaf);
            bytes += vec_bytes(&node.path) + node.path.iter().map(String::capacity).sum::<usize>();
            if let Some(bank) = &node.bank {
                bytes +=
                    vec_bytes(&bank.regret) + vec_bytes(&bank.average) + vec_bytes(&bank.frozen);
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

        bytes += vec_bytes(&self.kernels);
        bytes + rows_bytes(&lp.a) + vec_bytes(&lp.b) + vec_bytes(&lp.c) + rows_bytes(&lp.payoff)
    }
}

fn vec_bytes<T>(values: &Vec<T>) -> usize {
    values.capacity() * size_of::<T>()
}

fn rows_bytes<T>(rows: &Vec<Vec<T>>) -> usize {
    vec_bytes(rows) + rows.iter().map(vec_bytes).sum::<usize>()
}

pub struct TrainingCache {
    reuse_children: bool,
    reuse_basis: bool,
    geometries: Vec<Compiled>,
    ordered_boards: Box<[u16; BOARD_SLOTS]>,
    classes: Vec<PayoffClass>,
    bytes: usize,
    payoff_bytes: usize,
    checked_bytes: usize,
}
impl TrainingCache {
    pub fn new(reuse_children: bool, reuse_basis: bool) -> Self {
        let geometries = Vec::with_capacity(MAX_GEOMETRIES);
        let ordered_boards = Box::new([0; BOARD_SLOTS]);
        let bytes = vec_bytes(&geometries) + size_of::<[u16; BOARD_SLOTS]>();
        Self {
            reuse_children,
            reuse_basis,
            geometries,
            ordered_boards,
            classes: Vec::new(),
            bytes,
            payoff_bytes: 0,
            checked_bytes: 0,
        }
    }

    fn available_for_geometry(&self) -> usize {
        CACHE_BUDGET_BYTES - self.bytes + self.payoff_bytes
    }

    fn reserve_geometry(&mut self, bytes: usize) -> bool {
        if bytes > self.available_for_geometry() {
            return false;
        }
        // New betting shapes can arrive late in a traversal. Reclaim exact
        // results first so they cannot strand an otherwise reusable workspace.
        self.reclaim_checked(bytes);
        if bytes <= CACHE_BUDGET_BYTES - self.bytes {
            return true;
        }
        // Terminal weights are also reconstructible from the ordered board.
        for slot in self.geometries.iter_mut().flat_map(|g| &mut g.kernels) {
            if let Some(kernel) = slot.take() {
                let freed = kernel.heap_bytes();
                self.payoff_bytes -= freed;
                self.bytes -= freed;
                if bytes <= CACHE_BUDGET_BYTES - self.bytes {
                    return true;
                }
            }
        }
        unreachable!("geometry fits after reclaiming payoff allocations");
    }

    fn reserve_payoff(&mut self, bytes: usize, room_for_child: bool) -> bool {
        let available = CACHE_BUDGET_BYTES - self.bytes + self.checked_bytes;
        if bytes > available {
            return false;
        }
        // Preserve room for the first checked solve so a new payoff class can
        // reuse child values on subsequent arrivals of the same class.
        let with_first_child =
            bytes + usize::from(room_for_child && self.reuse_children) * size_of::<CheckedChild>();
        self.reclaim_checked(if with_first_child <= available {
            with_first_child
        } else {
            bytes
        });
        true
    }

    fn reclaim_checked(&mut self, bytes: usize) {
        if bytes <= CACHE_BUDGET_BYTES - self.bytes || self.checked_bytes == 0 {
            return;
        }
        for kernel in self
            .geometries
            .iter_mut()
            .flat_map(|g| g.kernels.iter_mut().flatten())
        {
            let freed = kernel.clear_checked();
            self.checked_bytes -= freed;
            self.payoff_bytes -= freed;
            self.bytes -= freed;
            if bytes <= CACHE_BUDGET_BYTES - self.bytes || self.checked_bytes == 0 {
                return;
            }
        }
    }

    fn child(
        &mut self,
        ctx: &mut Context,
        state: &State,
        reach: &Reaches,
        options: &Options,
    ) -> (Values, f64, u32) {
        let mark = Instant::now();
        let Some(key) = RiverGeometry::new(state) else {
            let tree = Tree::build(ctx, state.clone(), false);
            return uncached(ctx, tree, reach, options, mark);
        };
        let (index, fresh) =
            if let Some(index) = self.geometries.iter().position(|entry| entry.key == key) {
                ctx.sequence_stats.geometry_hits += 1;
                (index, false)
            } else {
                ctx.sequence_stats.geometry_misses += 1;
                let mut tree = Tree::build(ctx, state.clone(), false);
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
                for node in &mut tree.nodes {
                    if let Some(bank) = &mut node.bank {
                        bank.frozen.reserve_exact(bank.average.len());
                    }
                }
                let kernels = std::iter::repeat_with(|| None)
                    .take(max_classes(ctx.game.spec.board.len()))
                    .collect();
                let mut entry = Compiled {
                    key,
                    tree,
                    form,
                    workspace,
                    basis: None,
                    kernels,
                };
                let mut bytes = entry.heap_bytes();
                let available = self.available_for_geometry();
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
                let retained = self.reserve_geometry(bytes);
                let nanos = assemble.elapsed().as_nanos();
                ctx.sequence_stats.assembly_ns += nanos;
                ctx.child_solve_ns += nanos;
                if !retained {
                    ctx.max_live_child_nodes = ctx.max_live_child_nodes.max(entry.tree.nodes());
                    return entry.solve(ctx, reach, options).0;
                }
                self.bytes += bytes;
                self.geometries.push(entry);
                (self.geometries.len() - 1, true)
            };
        let load = if fresh { Instant::now() } else { mark };
        let class = self.payoff_class(ctx, &state.board);
        let count = ctx.n[0] * ctx.n[1] * self.geometries[index].form.terminals.len();
        let kernel_bytes = size_of::<PayoffKernel>() + count * size_of::<f64>();
        let admit_kernel = class
            .is_some_and(|class| self.geometries[index].kernels[class].is_none())
            && self.reserve_payoff(kernel_bytes, true);
        let entry = &mut self.geometries[index];
        let bits = reach.map(|seat| seat.map(f64::to_bits));
        let kernel = class.map(|class| &mut entry.kernels[class]);
        let mut kernel = match kernel {
            Some(slot) if slot.is_some() => {
                ctx.sequence_stats.payoff_hits += 1;
                slot.as_deref_mut()
            }
            slot => {
                ctx.sequence_stats.payoff_misses += 1;
                if !fresh {
                    update_board(&mut entry.tree, &state.board);
                    for (_, id) in &entry.form.terminals {
                        let node = &mut entry.tree.nodes[*id];
                        node.leaf.copy_from_slice(&ctx.leaf(&node.state));
                    }
                }
                if let Some(slot) = slot.filter(|_| admit_kernel) {
                    let mut terminal_weights = Vec::with_capacity(count);
                    for (_, id) in &entry.form.terminals {
                        terminal_weights.extend_from_slice(&entry.tree.nodes[*id].leaf);
                    }
                    let kernel = Box::new(PayoffKernel {
                        terminal_weights: terminal_weights.into_boxed_slice(),
                        checked: Vec::new(),
                        next: 0,
                        recent: 0,
                    });
                    let bytes = kernel.heap_bytes();
                    self.bytes += bytes;
                    self.payoff_bytes += bytes;
                    *slot = Some(kernel);
                }
                None
            }
        };
        if self.reuse_children && options.child_solver == ChildSolver::SequenceForm {
            if let Some((class, cached)) = class.zip(kernel.as_deref_mut()) {
                if let Some(child) = cached.get(&bits) {
                    let masses = &self.classes[class].masses;
                    if let Some(error) =
                        Tree::checked_child_error_with_masses(ctx, &child.values, options, masses)
                    {
                        ctx.child_build_ns += load.elapsed().as_nanos();
                        ctx.lp_attempts += 1;
                        ctx.lp_successes += 1;
                        ctx.sequence_stats.child_hits += 1;
                        ctx.sequence_stats.saved_pivots += child.cold_pivots as u64;
                        return (child.values.clone(), error, 0);
                    }
                }
            }
        }

        // Only an actual solve needs a scratch tree. The public traversal
        // retains the input arrival order even when classes share a kernel.
        if let Some(cached) = kernel {
            update_board(&mut entry.tree, &state.board);
            let pair_count = ctx.n[0] * ctx.n[1];
            for ((_, id), row) in entry
                .form
                .terminals
                .iter()
                .zip(cached.terminal_weights.chunks_exact(pair_count))
            {
                entry.tree.nodes[*id].leaf.copy_from_slice(row);
            }
        }
        ctx.child_build_ns += load.elapsed().as_nanos();
        ctx.max_live_child_nodes = ctx.max_live_child_nodes.max(entry.tree.nodes());
        let (result, pivots) = entry.solve(ctx, reach, options);
        let kernel = class.and_then(|class| entry.kernels[class].as_deref_mut());
        if let Some((cold_pivots, cached)) = pivots.zip(kernel).filter(|_| self.reuse_children) {
            let extra = cached.grow_checked(CACHE_BUDGET_BYTES - self.bytes);
            self.bytes += extra;
            self.payoff_bytes += extra;
            self.checked_bytes += extra;
            cached.save(CheckedChild {
                reach: bits,
                values: result.0.clone(),
                cold_pivots,
            });
        }
        ctx.sequence_stats.retained_bytes = self.bytes;
        ctx.sequence_stats.peak_retained_bytes =
            ctx.sequence_stats.peak_retained_bytes.max(self.bytes);
        result
    }

    fn payoff_class(&mut self, ctx: &mut Context, board: &[u8]) -> Option<usize> {
        let root = &ctx.game.spec.board;
        let root_len = root.len();
        if !board.starts_with(root) {
            return None;
        }
        let slot = board_slot(board);
        if self.ordered_boards[slot] != 0 {
            return Some(usize::from(self.ordered_boards[slot] - 1));
        }
        let mut outcomes = [0; 2];
        for (pair, row) in ctx.outcomes(board).iter().enumerate() {
            let outcome = row.iter().position(|&p| p == 1.0).map_or(0, |k| k + 1) as u64;
            outcomes[pair / 32] |= outcome << (2 * (pair % 32));
        }
        let class = if let Some(i) = self.classes.iter().position(|c| c.outcomes == outcomes) {
            i
        } else {
            if self.classes.len() == self.classes.capacity() {
                let grow = self
                    .classes
                    .capacity()
                    .max(4)
                    .min(max_classes(root_len) - self.classes.len());
                if grow == 0 || !self.reserve_payoff(grow * size_of::<PayoffClass>(), false) {
                    return None;
                }
                let previous = vec_bytes(&self.classes);
                self.classes.reserve_exact(grow);
                self.bytes += vec_bytes(&self.classes) - previous;
            }
            let i = self.classes.len();
            self.classes.push(PayoffClass {
                outcomes,
                masses: ctx.masses(board, &ctx.reach()),
            });
            i
        };
        self.ordered_boards[slot] = (class + 1) as u16;
        if root_len == 3 {
            // Reversing the two public arrivals keeps the same terminal rank
            // and blockers, while their ordered traversal remains distinct.
            let reverse = usize::from(board[4]) * CARDS + usize::from(board[3]);
            self.ordered_boards[reverse] = (class + 1) as u16;
        }
        Some(class)
    }
}

fn max_classes(root_board_len: usize) -> usize {
    match root_board_len {
        3 => 49 * 48 / 2,
        4 => 48,
        5 => 1,
        _ => unreachable!("validated root board"),
    }
}

fn board_slot(board: &[u8]) -> usize {
    usize::from(board[3]) * CARDS + usize::from(board[4])
}

fn update_board(tree: &mut Tree, board: &[u8]) {
    if tree.nodes[0].state.board != board {
        for node in &mut tree.nodes {
            node.state.board.copy_from_slice(board);
        }
    }
}

pub fn training_child(
    ctx: &mut Context,
    state: &State,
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
    use super::super::super::specification;
    use super::*;
    use postflop_core::{cards::Combo, game::ComboWeight};

    #[test]
    fn growing_a_wrapped_result_buffer_preserves_eviction_order_and_budget() {
        let mut kernel = PayoffKernel {
            terminal_weights: Box::default(),
            checked: Vec::new(),
            next: 0,
            recent: 0,
        };
        let child = |id: u64| CheckedChild {
            reach: [[id; 8]; 2],
            values: Values::zero([2, 2]),
            cold_pivots: id as usize,
        };
        let bytes = size_of::<CheckedChild>();
        assert_eq!(kernel.grow_checked(bytes - 1), 0);
        for id in 1..=2 {
            assert_eq!(kernel.grow_checked(bytes), bytes);
            kernel.save(child(id));
        }
        kernel.save(child(3)); // Evict 1, leaving 2 as the oldest.
        assert_eq!(kernel.grow_checked(bytes), bytes);
        kernel.save(child(4));
        for id in 2..=4 {
            assert_eq!(
                kernel.get(&child(id).reach).unwrap().cold_pivots,
                id as usize
            );
        }
        kernel.save(child(5));
        assert!(kernel.get(&child(2).reach).is_none());
        assert!(kernel.get(&child(3).reach).is_some());
        assert_eq!(kernel.clear_checked(), 3 * bytes);
        assert!(kernel.get(&child(5).reach).is_none());
    }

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
            ([24, 33], [[1.0, 1.0], [1.0, 1.0]], true),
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
            let (fast, error, updates) = training_child(&mut cached, &state, &reach, &options);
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
            assert_ne!(table.ordered_boards[board_slot(&expected_board)], 0);
            if !hit {
                assert_eq!(
                    table.geometries[0].tree.nodes[0].state.board,
                    expected_board
                );
            }
            assert!(table.bytes <= CACHE_BUDGET_BYTES);
        }
        assert_eq!(cached.sequence_stats.geometry_hits, 6);
        assert_eq!(cached.sequence_stats.payoff_hits, 5);
        assert_eq!(cached.lp_successes, control.lp_successes);
        assert_eq!(cached.lp_fallbacks, control.lp_fallbacks);
        let table = cached.sequence_training.as_ref().unwrap();
        let first = table.geometries[0].kernels[0].as_deref().unwrap();
        assert!(first.checked.capacity() < CHECKED_PER_CLASS);
        assert_eq!(
            cached.lp_pivots + cached.sequence_stats.saved_pivots,
            control.lp_pivots
        );

        let state = root_for(&cached, [24, 28]);
        let reach = cached.reach();
        let hits = cached.sequence_stats.child_hits;
        let rejected = Options {
            child_error_bb: -1.0,
            child_max_updates: 1,
            ..options.clone()
        };
        assert_eq!(training_child(&mut cached, &state, &reach, &rejected).2, 1);
        assert_eq!(cached.sequence_stats.child_hits, hits);
        assert_eq!(training_child(&mut cached, &state, &reach, &options).2, 0);
        assert_eq!(cached.sequence_stats.child_hits, hits + 1);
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
    fn late_geometry_reclaims_payoff_cache_space() {
        let mut spec = specification("flop-fresh-high");
        spec.stacks = [20 * u64::from(spec.units_per_bb); 2];
        for (range, hands) in spec.ranges.iter_mut().zip([
            [(46, 42, 0.55), (36, 32, 0.35)],
            [(42, 38, 0.50), (39, 35, 0.40)],
        ]) {
            range.extend(hands.map(|(a, b, weight)| ComboWeight {
                combo_key: Combo::new(a, b).key() as u16,
                weight,
            }));
        }
        let mut cached = Context::new(spec.clone());
        cached.enable_basis_cache(true);
        let mut control = Context::new(spec);
        let rules = &cached.game.spec.betting;
        let river = |line: [&str; 2]| {
            let turn = cached
                .game
                .root()
                .play(line[0], rules)
                .unwrap()
                .play(line[1], rules)
                .unwrap()
                .deal(24, rules)
                .unwrap();
            turn.play("check", rules)
                .unwrap()
                .play("check", rules)
                .unwrap()
                .deal(28, rules)
                .unwrap()
        };
        let first = river(["check", "check"]);
        let second = river(["wager:1000", "call"]);
        let reach = cached.reach();
        let options = Options {
            child_solver: ChildSolver::SequenceForm,
            child_max_updates: 1,
            ..Options::default()
        };
        let compare = |cached: &mut Context, control: &mut Context, state: &State| {
            let (fast, error, updates) = training_child(cached, state, &reach, &options);
            let mut cold = Tree::build(control, state.clone(), false);
            let (slow, cold_error, cold_updates) = cold.solve_child(control, &reach, &options);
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
                (cold_error.to_bits(), cold_updates)
            );
        };
        compare(&mut cached, &mut control, &first);

        // Fill unused payoff slots with result buffers without having to solve
        // hundreds of unrelated boards before reaching the second geometry.
        let cache = cached.sequence_training.as_mut().unwrap();
        let entry = &mut cache.geometries[0];
        let weights = entry.kernels[0].as_ref().unwrap().terminal_weights.clone();
        let bytes = size_of::<PayoffKernel>()
            + size_of_val(weights.as_ref())
            + CHECKED_PER_CLASS * size_of::<CheckedChild>();
        for slot in entry.kernels.iter_mut().skip(cache.classes.len()) {
            if bytes > CACHE_BUDGET_BYTES - cache.bytes {
                break;
            }
            let kernel = Box::new(PayoffKernel {
                terminal_weights: weights.clone(),
                checked: Vec::with_capacity(CHECKED_PER_CLASS),
                next: 0,
                recent: 0,
            });
            let bytes = kernel.heap_bytes();
            cache.bytes += bytes;
            cache.payoff_bytes += bytes;
            cache.checked_bytes += vec_bytes(&kernel.checked);
            *slot = Some(kernel);
        }
        assert!(CACHE_BUDGET_BYTES - cache.bytes < entry.heap_bytes());

        compare(&mut cached, &mut control, &second);
        compare(&mut cached, &mut control, &first);
        compare(&mut cached, &mut control, &second);
        assert_eq!(cached.sequence_stats.geometry_misses, 2);
        assert_eq!(cached.sequence_stats.geometry_hits, 2);
        assert!(cached.sequence_stats.payoff_hits >= 1);
        assert!(cached.sequence_stats.peak_retained_bytes <= CACHE_BUDGET_BYTES);
        let cache = cached.sequence_training.as_mut().unwrap();
        assert!(cache.geometries.iter().all(|entry| entry.basis.is_some()));

        // A new payoff kernel can displace checked results while retaining
        // every existing terminal table under the same byte cap.
        let bytes = cache.bytes;
        let terminal_bytes = cache.payoff_bytes - cache.checked_bytes;
        assert!(cache.reserve_payoff(CACHE_BUDGET_BYTES - bytes + 1, true));
        assert!(cache.bytes < bytes);
        assert_eq!(cache.payoff_bytes - cache.checked_bytes, terminal_bytes);

        // Geometry can also displace terminal weights when checked rows alone
        // cannot make room. A request beyond capacity leaves the cache intact.
        let bytes = cache.bytes;
        let available = cache.available_for_geometry();
        assert!(!cache.reserve_geometry(available + 1));
        assert_eq!(cache.bytes, bytes);
        assert!(cache.reserve_geometry(available));
        assert_eq!(cache.bytes + available, CACHE_BUDGET_BYTES);
        assert_eq!(cache.payoff_bytes, 0);
        assert_eq!(cache.checked_bytes, 0);
        assert!(cache
            .geometries
            .iter()
            .flat_map(|entry| &entry.kernels)
            .all(Option::is_none));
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
        let initial = training_child(&mut ctx, &state, &reach, &options);
        assert_eq!(initial.2, 0);
        assert_eq!(ctx.sequence_stats.basis_attempts, 1);
        let pivots = ctx.lp_pivots;

        let warm = training_child(&mut ctx, &state, &reach, &options);
        assert_eq!(warm.2, 0);
        assert_eq!(ctx.sequence_stats.basis_hits, 2);
        assert_eq!(ctx.lp_pivots, 2 * pivots);
        assert!(ctx.sequence_stats.basis_saved_pivots > 0);

        // Force the child quality gate to reject even an optimal LP.
        options.child_error_bb = -1.0;
        let fallback = training_child(&mut ctx, &state, &reach, &options);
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
