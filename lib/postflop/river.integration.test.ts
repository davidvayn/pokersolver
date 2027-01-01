import { readFileSync } from 'node:fs';
import { spawnSync } from 'node:child_process';
import { beforeAll, describe, expect, it } from 'vitest';
import * as wasm from './pkg/postflop_core.js';
import { exactRange, initialRiverDraft, riverGame } from './study';
import { benchmarkGame } from './fixtures';
import reference from '@/data/postflop/reference-v1.json';
import turnRecord from '@/data/postflop/turn-m3-validation.json';
import { evaluate } from '@/lib/evaluator';
import { decodeSolverPlan } from './backend';
import { prepareDecisionReplay, replayDecision } from './decision-worker-core';
import type { CoreState, ExpandedAudit, ExpandedCandidate, PostflopGameSpec, RiverSnapshot, RiverView, TrainingSchedule } from './types';

const enabled = process.env.POSTFLOP_CORE_PARITY === '1';
interface AuditNode { id: number; state: CoreState; children: number[]; cards: number[]; actions: Array<{ id: string }>; rows: Array<{ comboKey: number; probabilities: number[] }> }
interface Dump { game: PostflopGameSpec; snapshot: RiverSnapshot; nodes: AuditNode[] }
function native(game: PostflopGameSpec, iterations: number, dump = false, trainingSchedule?: TrainingSchedule) {
  const result = spawnSync('postflop-core/target/release/river', [], { input: JSON.stringify({ game, iterations, dump, trainingSchedule }), encoding: 'utf8', maxBuffer: 128 * 1024 * 1024, timeout: 120_000 });
  if (result.error) throw result.error;
  expect(result.status, result.stderr).toBe(0);
  const reply = JSON.parse(result.stdout); expect(reply.ok, result.stdout.slice(0, 1000)).toBe(true);
  return reply.result as { snapshot: RiverSnapshot; view: RiverView | null; dump: Dump | null };
}
function cards(key: number): number[] { const hi = Math.floor((1 + Math.sqrt(1 + 8 * key)) / 2); return [hi, key - hi * (hi - 1) / 2]; }
function compatible(a: number, b: number) { return !cards(a).some(c => cards(b).includes(c)); }

/** Independent O(pairs * nodes) oracle, deliberately not the strength sweep or
 * training recurrence. It maximizes only after summing hidden opponent hands. */
function audit(dump: Dump) {
  const { game, nodes } = dump;
  const utilities = new Map<string, number>();
  function utility(n: AuditNode, p: number, own: number, opponent: number) {
    const key = `${n.id}:${p}:${own}:${opponent}`; if (utilities.has(key)) return utilities.get(key)!;
    const s = n.state, matched = Math.min(...s.streetBets), pot = s.potBeforeStreet + 2 * matched;
    const stacks = s.stacks.map((stack, q) => stack + s.streetBets[q] - matched);
    let winner = s.winner;
    if (s.phase === 'showdown') {
      const a = evaluate([...s.board, ...cards(own)]), b = evaluate([...s.board, ...cards(opponent)]);
      winner = a === b ? null : a > b ? p as 0 | 1 : 1 - p as 0 | 1;
    }
    const award = winner === null ? Math.floor(pot / 2) + (p === 0 ? pot % 2 : 0) : winner === p ? pot : 0;
    const value = (stacks[p] + award - game.stacks[p]) / game.unitsPerBb; utilities.set(key, value); return value;
  }
  function walk(id: number, p: number, own: number, opponents: Array<[number, number]>, best: boolean): number {
    const n = nodes[id];
    if (cards(own).some(c => n.state.board.includes(c))) return 0;
    if (n.state.phase === 'chance') return n.children.reduce((sum, child, i) => sum + walk(child, p, own, opponents.filter(([other]) => !cards(other).includes(n.cards[i])).map(([other, w]) => [other, w / (48-n.state.board.length)]), best), 0);
    if (n.state.phase !== 'decision') return opponents.reduce((sum, [other, w]) => sum + w * utility(n, p, own, other), 0);
    const values = n.children.map((child, a) => walk(child, p, own, n.state.toAct === p ? opponents : opponents.map(([other, w]) => [other, w * n.rows.find(r => r.comboKey === other)!.probabilities[a]]), best));
    if (n.state.toAct !== p) return values.reduce((s, v) => s + v, 0);
    if (best) return Math.max(...values);
    const row = n.rows.find(r => r.comboKey === own)!;
    return values.reduce((s, v, a) => s + v * row.probabilities[a], 0);
  }
  let joint = 0;
  const profile = [0, 0], response = [0, 0];
  for (let p = 0; p < 2; p++) for (const row of game.ranges[p]) {
    const opponents: Array<[number, number]> = game.ranges[1 - p].filter(r => compatible(row.comboKey, r.comboKey)).map(r => [r.comboKey, r.weight]);
    if (p === 0) joint += row.weight * opponents.reduce((s, [, w]) => s + w, 0);
    profile[p] += row.weight * walk(0, p, row.comboKey, opponents, false);
    response[p] += row.weight * walk(0, p, row.comboKey, opponents, true);
  }
  return { profile: profile.map(v => v / joint), response: response.map(v => v / joint), walk };
}

// Independently lift a tiny native tree. When a single opportunity is requested,
// remove all other new actions on shared histories. The first unmatched branch
// retains the complete reference continuation, even for zero-probability rows.
function liftedRiver(base: Dump, reference: Dump, only?: ExpandedCandidate): Dump {
  const nodes = [...reference.nodes];
  function visit(small: AuditNode, large: AuditNode, path: string[]) {
    if (small.state.phase !== 'decision') return;
    const edges = large.actions.map(({ id }, i) => ({
      id, child: large.children[i], source: small.actions.findIndex(a => a.id === id),
    })).filter(edge => edge.source >= 0 || !only ||
      (edge.id === only.actionId && path.join('/') === only.path.join('/')));
    nodes[large.id] = {
      ...large, actions: edges.map(({ id }) => ({ id })), children: edges.map(e => e.child),
      rows: small.rows.map(row => ({ comboKey: row.comboKey,
        probabilities: edges.map(e => e.source < 0 ? 0 : row.probabilities[e.source]),
      })),
    };
    for (const edge of edges) if (edge.source >= 0) {
      visit(base.nodes[small.children[edge.source]], reference.nodes[edge.child], [...path, edge.id]);
    }
  }
  visit(base.nodes[0], reference.nodes[0], []);
  return { ...reference, nodes };
}

describe.runIf(enabled)('complete river frozen-policy audit', () => {
  let memory: WebAssembly.Memory;
  beforeAll(() => {
    memory = wasm.initSync({ module: readFileSync('lib/postflop/pkg/postflop_core_bg.wasm') }).memory;
  });

  it.each(['learned', 'conditioned'] as const)('audits a qualified %s policy independently and reproduces it in decision replay', initialization => {
    const game = structuredClone(reference.fixtures[0].game) as PostflopGameSpec;
    const trainingSchedule = `wide-flop-${initialization}` as const;
    expect(() => new wasm.RiverSession(JSON.stringify({ game, trainingSchedule }))).toThrow(/flop root/);
    game.board = [0, 5, 10];
    game.stacks = [1000, 1000];
    game.lastFullRaise = game.betting.minBet = 500;
    game.ranges = [exactRange('AsAh:0.7,KsKh:0.3,8c7d:0.4'), exactRange('AsQs:0.4,JhJd:0.8,8h7h:0.3')];
    game.betting.includeAllIn = false;
    game.betting.maxRaises = 0;
    for (const grid of game.betting.streets) {
      grid.bets = [[], []];
      grid.raises = [[], []];
    }
    const bet = { kind: 'to', chips: 500 } as const;
    game.betting.streets[0].bets[0] = [bet];
    game.betting.streets[2].bets[0] = [bet];
    const options = { targetPotFraction: 0.005, memoryBudgetBytes: 512 * 1024 ** 2 };
    const iterations = 128;
    const result = native(game, iterations, true, trainingSchedule);
    expect(result.dump).not.toBeNull();
    const oracle = audit(result.dump!);
    const session = new wasm.RiverSession(JSON.stringify({ game, options, trainingSchedule }));
    const path = ['check', 'check', 'card:1', 'check', 'check', 'card:2'];
    let snapshot: RiverSnapshot;
    let view: RiverView;
    try {
      session.step(1);
      session.step(63);
      session.step(64);
      snapshot = JSON.parse(session.checkpoint());
      expect(snapshot).toEqual(result.snapshot);
      expect(snapshot.algorithm).toBe(`exact-flop-turn-river-weighted-dcfr-${initialization}-v1`);
      expect(snapshot.layout).toBe('shared-betting-geometry-distinct-history-i16-u16-v1');
      expect(snapshot.quality.qualified).toBe(true);
      expect(snapshot.quality.requestedPotFraction).toBe(0.005);
      expect(snapshot.quality.attainedPotFraction).toBeLessThanOrEqual(0.005);
      for (const player of [0, 1]) {
        expect(snapshot.quality.profileValueBb[player]).toBeCloseTo(oracle.profile[player], 8);
        expect(snapshot.quality.bestResponseValueBb[player]).toBeCloseTo(oracle.response[player], 8);
      }
      const nashConv = oracle.response[0] + oracle.response[1] - oracle.profile[0] - oracle.profile[1];
      expect(snapshot.quality.nashConvBb).toBeCloseTo(nashConv, 8);
      expect(JSON.parse(session.view(snapshot.strategyKey, '[]'))).toEqual(result.view);
      view = JSON.parse(session.view(snapshot.strategyKey, JSON.stringify(path)));
      expect(view.state.board).toEqual([0, 5, 10, 1, 2]);
      expect(view.actions.map(action => action.id)).toEqual(['check', 'wager:500']);
    } finally { session.free(); }
    const input = { game, snapshot, options, path, actor: 0 as const, comboKey: game.ranges[0][0].comboKey,
      retainedMemoryBytes: memory.buffer.byteLength, computeThreads: 1 as const };
    const prepared = prepareDecisionReplay(input, wasm);
    expect(prepared.schedule).toBe(trainingSchedule);
    const observations = replayDecision(input, prepared, wasm, memory, () => {});
    expect(observations).toHaveLength(3);
    expect(observations[0]).toEqual({ snapshot, view });
    expect(observations.slice(1).every(({ snapshot: later }) => later.algorithm === snapshot.algorithm &&
      later.quality.qualified && later.quality.attainedPotFraction <= 0.005)).toBe(true);
    const forged = { ...input, snapshot: { ...snapshot, strategyKey: '0'.repeat(64) } };
    expect(() => replayDecision(forged, prepared, wasm, memory, () => {})).toThrow('snapshot identity');
  }, 120_000);

  it('reproduces each WASM omission score with an independent native-dump best response', () => {
    const settings = { ...initialRiverDraft, pot: '20', oopStack: '85', ipStack: '85',
      oopRange: 'AhAd,KhKd:0.5,9h8h', ipRange: 'AhQh:0.75,KsKh,JsTs', maxRaises: '1',
      oopBet: '75%', ipBet: '75%', oopRaise: '', ipRaise: '' };
    const base = riverGame(settings);
    const extra = riverGame({ ...settings, oopBet: '5%,75%,150%', ipBet: '10%,75%,150%',
      oopRaise: '50%', ipRaise: '100%' });
    const small = new wasm.RiverSession(JSON.stringify({ game: base }));
    const large = new wasm.RiverSession(JSON.stringify({ game: extra }));
    function solve(session: wasm.RiverSession, game: PostflopGameSpec) {
      for (let i = 0; i < 64; i++) {
        session.step(64);
        const snapshot: RiverSnapshot = JSON.parse(session.check());
        if (!snapshot.quality.qualified) continue;
        const result = native(game, snapshot.iterations, true);
        expect(result.snapshot.strategyKey).toBe(snapshot.strategyKey);
        return result.dump!;
      }
      throw new Error('River failed to qualify');
    }
    try {
      expect(() => small.finish_training()).toThrow();
      const a = solve(small, base);
      expect(() => small.audit_expanded(large)).toThrow();
      const b = solve(large, extra);
      const original = small.view(a.snapshot.strategyKey, '[]');
      const report: ExpandedAudit = JSON.parse(small.audit_expanded(large));
      const restricted = audit(a), expanded = audit(liftedRiver(a, b));
      for (const p of [0, 1]) {
        expect(report.profileValueBb[p]).toBeCloseTo(restricted.profile[p], 10);
        expect(report.restrictedBestResponseValueBb[p]).toBeCloseTo(restricted.response[p], 10);
        expect(report.expandedBestResponseValueBb[p]).toBeCloseTo(expanded.response[p], 10);
      }
      expect(report.candidates).toHaveLength(6);
      expect(report.candidates.some(c => c.path.length === 2)).toBe(true);
      expect(report.candidates.some(c => c.gainBb > 1e-6)).toBe(true);
      for (const candidate of report.candidates) {
        const one = audit(liftedRiver(a, b, candidate));
        const p = candidate.actor;
        expect(candidate.gainBb).toBeCloseTo(one.response[p] - restricted.response[p], 10);
      }
      expect(() => large.audit_expanded(small)).toThrow();
      small.finish_training();
      small.finish_training();
      expect(() => small.step(1)).toThrow();
      expect(JSON.parse(small.check())).toEqual(a.snapshot);
      expect(JSON.parse(small.audit_expanded(large))).toEqual(report);
      expect(small.view(a.snapshot.strategyKey, '[]')).toBe(original);
      large.step(1);
      expect(() => small.audit_expanded(large)).toThrow();
    } finally { large.free(); small.free(); }
  });
  it('preserves M3 frozen policy fingerprints through metadata/cache refactors', () => {
    for (const id of ['turn-rainbow', 'turn-stress-facing-short']) {
      const recorded = turnRecord.pilots.find(p => p.case === id)!;
      const game = benchmarkGame(id);
      if (id === 'turn-rainbow') {
        game.betting.maxRaises = 1;
        for (const grid of game.betting.streets) grid.bets = [[{kind:'pot',basisPoints:7500}],[{kind:'pot',basisPoints:7500}]];
      }
      const session = new wasm.RiverSession(JSON.stringify({game}));
      try {
        let left = recorded.iterations;
        while (left) { const n = Math.min(left,64); session.step(n); left -= n; }
        const snapshot: RiverSnapshot = JSON.parse(session.check());
        expect(snapshot.gameKey).toBe(recorded.gameKey); expect(snapshot.strategyKey).toBe(recorded.strategyKey);
        expect(snapshot.quality.nashConvBb).toBe(recorded.nashConvBb);
      } finally { session.free(); }
    }
  });
  // The 128 x 128 fixture has seven marginal indexes within 32 bytes of
  // the limit. Pointer width must never change the training arithmetic.
  it.each([
    [64, 65, 'wide-flop-batched'],
    [128, 128, 'wide-flop-batched'],
    [129, 128, 'wide-flop-batched'],
    [256, 255, 'wide-flop-batched-extended'],
    [32, 32, 'wide-flop-seeded'],
    [32, 63, 'wide-flop-seeded'],
    [128, 128, 'wide-flop-seeded'],
    [256, 255, 'wide-flop-seeded'],
  ] as const)('replays %i x %i river training with %s in scalar WASM', (oop, ip, trainingSchedule) => {
    const game: PostflopGameSpec = oop > 128
      ? JSON.parse(readFileSync('data/postflop/dcfr-extended-2026-12-21.json', 'utf8')).fixture256
      : JSON.parse(readFileSync('data/postflop/dcfr-wide-2026-12-19.json', 'utf8')).fixtures['128'];
    game.ranges = [game.ranges[0].slice(0, oop), game.ranges[1].slice(0, ip)];
    // Keep one history into each river. The two river sizes still exercise
    // the terminal kernel (or its narrow fallback) without a large test heap.
    game.betting.streets[0].bets = [[], []];
    game.betting.streets[1].bets = [[], []];
    // Explicit legacy 129 x 128 requests used the ordinary showdown and
    // card-by-card runout paths. Pin that policy from the 5d1853b45 WASM.
    const result = native(game, 4, false, trainingSchedule);
    if (oop === 129) {
      expect(result.snapshot.strategyKey).toBe('57069f97a14d7e25d7e8dcc3d45efa7ce943485d7354dcc8e5f2752842ccda7d');
    }
    const session = new wasm.RiverSession(JSON.stringify({ game, trainingSchedule }));
    try {
      session.step(1);
      session.step(3);
      expect(JSON.parse(session.check())).toEqual(result.snapshot);
    } finally { session.free(); }
  });
  it.each([
    'wide-flop-compact', 'wide-flop-accelerated', 'wide-flop-priority', 'wide-flop-adaptive', 'wide-flop-selective', 'wide-flop-cycle',
    'wide-flop-active', 'wide-flop-learned', 'wide-flop-conditioned',
  ] as const)('replays %s in scalar WASM past the old 256-hand cap', trainingSchedule => {
    const game = benchmarkGame('flop-stress-deep-full');
    game.ranges = [game.ranges[0].slice(0, 257), game.ranges[1].slice(-64)];
    game.betting.maxRaises = 0;
    game.betting.streets[0].bets = [[], []];
    game.betting.streets[1].bets = [[], []];
    const bet = { kind: 'to', chips: 1_000 } as const;
    game.betting.streets[2].bets = [[bet], [bet]];
    const encoded = JSON.stringify({ game, trainingSchedule });
    const plan = decodeSolverPlan(wasm.postflop_solver_plan(encoded, 0), 0);
    expect(plan.maximumPrivateRows).toBe(257);
    expect(plan.fits).toBe(true);
    if (trainingSchedule === 'wide-flop-adaptive') {
      const priority = JSON.stringify({ game, trainingSchedule: 'wide-flop-priority' });
      expect(decodeSolverPlan(wasm.postflop_solver_plan(encoded, 10), 10))
        .toEqual(decodeSolverPlan(wasm.postflop_solver_plan(priority, 10), 10));
    }
    if (trainingSchedule === 'wide-flop-cycle') {
      const selective = JSON.stringify({ game, trainingSchedule: 'wide-flop-selective' });
      const before = decodeSolverPlan(wasm.postflop_solver_plan(selective, 10), 10);
      const cycle = decodeSolverPlan(wasm.postflop_solver_plan(encoded, 10), 10);
      expect(cycle.gameKey).toBe(before.gameKey);
      expect(cycle.estimatedPeakBytes - before.estimatedPeakBytes).toBeGreaterThanOrEqual(0);
      expect(cycle.estimatedPeakBytes - before.estimatedPeakBytes).toBeLessThanOrEqual(6 * 1024 ** 2);
    }
    const result = native(game, 4, false, trainingSchedule);
    const session = new wasm.RiverSession(encoded);
    try {
      session.step(1);
      session.step(3);
      const snapshot: RiverSnapshot = JSON.parse(session.check());
      expect(snapshot).toEqual(result.snapshot);
      expect(snapshot.estimatedPeakBytes).toBe(plan.estimatedPeakBytes);
      expect(snapshot.layout).toBe('shared-betting-geometry-distinct-history-i16-u16-v1');
      expect(snapshot.quality.requestedPotFraction).toBe(0.005);
    } finally { session.free(); }
  });
  it.each([
    ['wide-flop', 'exact-flop-turn-river-weighted-dcfr-f64-v1'],
    ['wide-flop-batched', 'exact-flop-turn-river-weighted-dcfr-batched-f32x4-f64-v1'],
    ['wide-flop-batched-extended', 'exact-flop-turn-river-weighted-dcfr-batched-extended-f32x4-f64-v1'],
    ['wide-flop-seeded', 'exact-flop-turn-river-weighted-dcfr-seeded-f32x4-f64-v1'],
    ['wide-flop-compact', 'exact-flop-turn-river-weighted-dcfr-compact-v1'],
    ['wide-flop-accelerated', 'exact-flop-turn-river-weighted-dcfr-accelerated-v1'],
    ['wide-flop-priority', 'exact-flop-turn-river-weighted-dcfr-priority-v1'],
    ['wide-flop-adaptive', 'exact-flop-turn-river-weighted-dcfr-adaptive-v1'],
    ['wide-flop-selective', 'exact-flop-turn-river-weighted-dcfr-selective-v1'],
    ['wide-flop-cycle', 'exact-flop-turn-river-weighted-dcfr-cycle-v1'],
    ['wide-flop-active', 'exact-flop-turn-river-weighted-dcfr-active-v1'],
    ['wide-flop-extended', 'exact-flop-turn-river-weighted-dcfr-extended-f64-v1'],
    ['wide-flop-dense', 'exact-flop-turn-river-weighted-dcfr-dense-f64-v1'],
    ['wide-flop-runout', 'exact-flop-turn-river-weighted-dcfr-runout-f64-v1'],
  ] as const)('versions %s independently and preserves full flop evaluation and replay', (schedule, algorithm) => {
    const game = structuredClone(reference.fixtures[0].game) as PostflopGameSpec;
    expect(() => new wasm.RiverSession(JSON.stringify({game, trainingSchedule: schedule}))).toThrow(/flop root/);
    game.board = [0, 5, 10]; game.stacks = [1000,1000];
    game.ranges = [exactRange('AsAh:0.7,KsKh:0.3,8c7d:0.4'), exactRange('AsQs:0.4,JhJd:0.8,8h7h:0.3')];
    const compact = schedule === 'wide-flop-compact' || schedule === 'wide-flop-accelerated'
      || schedule === 'wide-flop-priority' || schedule === 'wide-flop-adaptive' || schedule === 'wide-flop-selective'
      || schedule === 'wide-flop-cycle' || schedule === 'wide-flop-active';
    if (compact || schedule === 'wide-flop-batched' || schedule === 'wide-flop-batched-extended' || schedule === 'wide-flop-seeded') {
      game.betting.minBet = 500;
      game.lastFullRaise = game.betting.minBet;
      game.betting.maxRaises = 0;
      game.betting.includeAllIn = true;
      game.betting.streets[2].bets = [[{ kind: 'to', chips: 500 }], [{ kind: 'to', chips: 500 }]];
    }
    if (schedule === 'wide-flop-active') {
      // Check/check and both bet/call lines must retain betting after the turn.
      game.stacks = [2000, 2000];
      const bet = { kind: 'to', chips: 500 } as const;
      game.betting.streets[0].bets = [[bet], [bet]];
      game.betting.streets[1].bets = [[], []];
    }
    const iterations = 128;
    const result = native(game, iterations, true, schedule);
    if (schedule === 'wide-flop-active') {
      const { nodes } = result.dump!;
      expect(nodes.filter(({ state, children }) => state.phase === 'chance' && state.board.length === 3 &&
        children.some(id => nodes[id].state.phase === 'decision')).length).toBeGreaterThan(1);
    }
    const oracle = audit(result.dump!);
    const run = (trainingSchedule?: TrainingSchedule) => {
      const session = new wasm.RiverSession(JSON.stringify({game, trainingSchedule}));
      try {
        session.step(1);
        session.step(63);
        if (trainingSchedule === 'wide-flop-active') session.checkpoint();
        session.step(64);
        return JSON.parse(session.check()) as RiverSnapshot;
      } finally { session.free(); }
    };
    const weighted = run(schedule);
    expect(weighted).toEqual(result.snapshot);
    expect(weighted.algorithm).toBe(algorithm);
    for (const p of [0,1]) {
      expect(weighted.quality.profileValueBb[p]).toBeCloseTo(oracle.profile[p], 8);
      expect(weighted.quality.bestResponseValueBb[p]).toBeCloseTo(oracle.response[p], 8);
    }
    const classic = run();
    expect(run('classic')).toEqual(classic);
    if (compact) {
      const options = { targetPotFraction: 0.005, memoryBudgetBytes: weighted.estimatedPeakBytes - 1 };
      expect(() => new wasm.RiverSession(JSON.stringify({ game, options, trainingSchedule: schedule }))).toThrow(/memory-budget|projected/);
      if (schedule === 'wide-flop-accelerated') {
        const legacy = run('wide-flop-compact');
        expect(weighted.estimatedPeakBytes).toBe(legacy.estimatedPeakBytes);
        expect(weighted.strategyKey).not.toBe(legacy.strategyKey);
      }
      if (schedule === 'wide-flop-priority') {
        const legacy = run('wide-flop-accelerated');
        expect(weighted.layout).toBe(legacy.layout);
        expect(weighted.strategyKey).not.toBe(legacy.strategyKey);
      }
      if (schedule === 'wide-flop-adaptive') {
        const legacy = run('wide-flop-priority');
        expect(weighted.estimatedPeakBytes).toBe(legacy.estimatedPeakBytes);
        expect(weighted.strategyKey).not.toBe(legacy.strategyKey);
      }
      if (schedule === 'wide-flop-selective') {
        const legacy = run('wide-flop-adaptive');
        expect(weighted.layout).toBe(legacy.layout);
        expect(weighted.strategyKey).not.toBe(legacy.strategyKey);
      }
      if (schedule === 'wide-flop-cycle') {
        const selective = run('wide-flop-selective');
        expect(weighted.layout).toBe(selective.layout);
        expect(weighted.strategyKey).not.toBe(selective.strategyKey);
      }
      if (schedule === 'wide-flop-active') {
        const cycle = run('wide-flop-cycle');
        expect(weighted.layout).toBe(cycle.layout);
        expect(weighted.strategyKey).not.toBe(cycle.strategyKey);
      }
    } else if (schedule !== 'wide-flop') {
      const previous = run('wide-flop');
      expect(weighted.estimatedPeakBytes).toBeGreaterThan(previous.estimatedPeakBytes);
      expect(weighted.strategyKey).not.toBe(previous.strategyKey);
      const options = { targetPotFraction: 0.005, memoryBudgetBytes: previous.estimatedPeakBytes };
      expect(() => new wasm.RiverSession(JSON.stringify({ game, options, trainingSchedule: schedule }))).toThrow(/memory-budget|projected/);
    }
    expect(weighted.gameKey).toBe(classic.gameKey);
    expect(weighted.comboActionCells).toBe(classic.comboActionCells);
    expect(weighted.strategyKey).not.toBe(classic.strategyKey);
    expect(weighted.quality.requestedPotFraction).toBe(0.005);
  });
  it.each([5, 4, 3])('matches native/WASM and independent pairwise evaluation on every %i-card-root history', (street) => {
    const game = structuredClone(reference.fixtures[0].game) as PostflopGameSpec;
    game.board = [0, 5, 10, 23, 28]; game.stacks = [12000, 18000];
    game.ranges = [exactRange('AA:0.7,KK:0.3,AKs:0.4,65s:0.2,JTs:0.5'), exactRange('QQ:0.4,JJ:0.8,AQs:0.3,87s:0.5')];
    if (street <= 4) {
      game.board = game.board.slice(0,street); game.ranges = [exactRange('AsAh:0.7,KsKh:0.3,8c7d:0.4'), exactRange('AsQs:0.4,JhJd:0.8,8h7h:0.3')];
      game.betting.maxRaises = 1;
      for (const grid of game.betting.streets) { grid.bets = [[{ kind: 'pot', basisPoints: 7500 }], [{ kind: 'pot', basisPoints: 5000 }]]; }
    }
    if (street === 3) game.stacks = [1000,1000];
    const iterations = street === 3 ? 128 : 1200;
    const result = native(game, iterations, true), dump = result.dump!, oracle = audit(dump);
    if (street === 3 && process.env.POSTFLOP_FLOP_TRACE === '1') console.log(JSON.stringify({ stage: 'bounded-flop-audit', snapshot: result.snapshot }));
    // Equal public amounts do not merge distinct trajectories/own memories.
    expect(new Set(dump.nodes.flatMap(n => n.children)).size).toBe(dump.nodes.length - 1);
    if (street === 4) expect(dump.nodes.some(n => n.state.toAct === 0 && n.children.some(c => dump.nodes[c].state.phase === 'chance' && dump.nodes[c].children.some(r => dump.nodes[r].state.toAct === 0)))).toBe(true);
    expect(result.snapshot.quality.qualified).toBe(true);
    if (street === 3) wasm.postflop_reset_allocation_peak();
    const session = new wasm.RiverSession(JSON.stringify({ game }));
    try {
      for (let i = 0; i < iterations; i++) session.step(1);
      const snapshot: RiverSnapshot = JSON.parse(session.check());
      expect(snapshot).toEqual(result.snapshot);
      if (street === 3) {
        expect(snapshot.strategyKey).toBe('57d1427706fb7c38b3d29e5380534fdc91b5d7d96b0306d1307956003d069e94');
        expect(snapshot.boardContexts).toBe(2402); expect(snapshot.boardKernels).toBe(1226);
        const prefix = ['check','check'];
        const one: RiverView = JSON.parse(session.view(snapshot.strategyKey, JSON.stringify([...prefix,'card:1',...prefix,'card:2'])));
        const two: RiverView = JSON.parse(session.view(snapshot.strategyKey, JSON.stringify([...prefix,'card:2',...prefix,'card:1'])));
        expect(one.nodeId).not.toBe(two.nodeId); expect(one.state.board.slice(3)).toEqual([1,2]); expect(two.state.board.slice(3)).toEqual([2,1]);
      }
      if (street === 3 && process.env.POSTFLOP_FLOP_TRACE === '1') console.log(JSON.stringify({stage:'bounded-flop-allocated', allocator:JSON.parse(wasm.postflop_allocation_stats())}));
      for (let p = 0; p < 2; p++) {
        expect(snapshot.quality.profileValueBb[p]).toBeCloseTo(oracle.profile[p], 8);
        expect(snapshot.quality.bestResponseValueBb[p]).toBeCloseTo(oracle.response[p], 8);
      }
      expect(snapshot.quality.nashConvBb).toBeCloseTo(oracle.response[0] + oracle.response[1] - oracle.profile[0] - oracle.profile[1], 8);
      function inspect(id: number, path: string[], reaches: Array<Map<number, number>>, chanceFactor = 1) {
        const node = dump.nodes[id], view: RiverView = JSON.parse(session.view(snapshot.strategyKey, JSON.stringify(path)));
        expect(view.nodeId).toBe(id); expect(view.actions.map(a => a.id)).toEqual(node.actions.map(a => a.id));
        const joint = [...reaches[0]].reduce((s, [key, w]) => s + w * [...reaches[1]].filter(([other]) => compatible(key, other)).reduce((m, [, v]) => m + v, 0), 0);
        const rootJoint = dump.game.ranges[0].reduce((s, row) => s + row.weight * dump.game.ranges[1].filter(r => compatible(row.comboKey, r.comboKey)).reduce((m, r) => m + r.weight, 0), 0);
        expect(view.reachProbability).toBeCloseTo(joint * chanceFactor / rootJoint, 10);
        if (view.terminalValueBb) expect(view.terminalValueBb[0] + view.terminalValueBb[1]).toBeCloseTo(snapshot.quality.startingPotBb, 8);
        if (node.state.phase === 'chance') {
          expect(view.chanceCards.map(c => c.card)).toEqual(node.cards);
          expect(view.terminalValueBb).toBeNull();
          if (joint > 0) expect(view.chanceCards.reduce((s, c) => s + c.probability!, 0)).toBeCloseTo(1, 10);
          node.cards.forEach((card, a) => {
            const next = reaches.map(r => new Map([...r].filter(([key]) => !cards(key).includes(card))));
            const nextJoint = [...next[0]].reduce((s, [key, w]) => s + w * [...next[1]].filter(([other]) => compatible(key, other)).reduce((m, [,v]) => m + v, 0), 0);
            if (joint > 0) expect(view.chanceCards[a].probability).toBeCloseTo(nextJoint / ((48-node.state.board.length) * joint), 12);
            else expect(view.chanceCards[a].probability).toBeNull();
            inspect(node.children[a], [...path, `card:${card}`], next, chanceFactor / (48-node.state.board.length));
          });
          return;
        }
        if (node.state.toAct === null) return;
        const p = node.state.toAct;
        expect(view.rows.map(r => r.comboKey)).toEqual(node.rows.filter(r => !cards(r.comboKey).some(c => node.state.board.includes(c))).map(r => r.comboKey));
        expect(view.rows.reduce((sum, row) => sum + row.posteriorWeight, 0)).toBeCloseTo(joint > 0 ? 1 : 0, 9);
        for (const row of view.rows) {
          const opponents: Array<[number, number]> = [...reaches[1 - p]].filter(([key]) => compatible(row.comboKey, key));
          const mass = opponents.reduce((s, [, w]) => s + w, 0);
          expect(row.posteriorWeight).toBeCloseTo(joint > 0 ? reaches[p].get(row.comboKey)! * mass / joint : 0, 10);
          node.children.forEach((child, a) => {
            if (mass === 0) expect(row.actionEvBb[a]).toBeNull();
            else expect(row.actionEvBb[a], JSON.stringify({ path, combo: row.comboKey, a, mass, opponents })).toBeCloseTo(oracle.walk(child, p, row.comboKey, opponents, false) / mass, 8);
          });
        }
        for (let a = 0; a < node.actions.length; a++) {
          const next = reaches.map(r => new Map(r));
          for (const row of node.rows) if (next[p].has(row.comboKey)) next[p].set(row.comboKey, next[p].get(row.comboKey)! * row.probabilities[a]);
          inspect(node.children[a], [...path, node.actions[a].id], next, chanceFactor);
        }
      }
      inspect(0, [], dump.game.ranges.map(r => new Map(r.map(row => [row.comboKey, row.weight]))));
      expect(() => session.view('0'.repeat(64), '[]')).toThrow();
      expect(() => session.view(snapshot.strategyKey, '["wager:999999999"]')).toThrow();
      session.step(1); expect(() => session.view(snapshot.strategyKey, '[]')).toThrow();
    } finally { session.free(); }
  }, 120_000);

  it('is deterministic across batch boundaries and rejects unqualified/street/budget requests', () => {
    const game = benchmarkGame('river-rainbow');
    const a = new wasm.RiverSession(JSON.stringify({ game })), b = new wasm.RiverSession(JSON.stringify({ game }));
    try {
      a.step(64); for (let i = 0; i < 64; i++) b.step(1);
      expect(JSON.parse(a.check())).toEqual(JSON.parse(b.check()));
      expect(() => a.step(0)).toThrow(); expect(() => a.step(65)).toThrow();
    } finally { a.free(); b.free(); }
    expect(() => new wasm.RiverSession(JSON.stringify({ game: benchmarkGame('flop-stress-deep-full') }))).toThrow(/memory-budget|tree-limit/);
    expect(() => new wasm.RiverSession(JSON.stringify({ game, options: { targetPotFraction: 0.020001, memoryBudgetBytes: 536870912 } }))).toThrow();
    expect(() => new wasm.RiverSession(JSON.stringify({ game, options: { targetPotFraction: 0.005, memoryBudgetBytes: 16777216 } }))).toThrow();
    const unfinished = new wasm.RiverSession(JSON.stringify({ game, options: { targetPotFraction: 1e-15, memoryBudgetBytes: 536870912 } }));
    try {
      expect(() => unfinished.checkpoint()).toThrow();
      expect(() => unfinished.check()).toThrow();
      unfinished.step(1);
      const intermediate = JSON.parse(unfinished.checkpoint());
      const s: RiverSnapshot = JSON.parse(unfinished.check());
      expect(s.quality.qualified).toBe(false);
      expect(intermediate).toEqual({ gameKey: s.gameKey, iterations: s.iterations, quality: s.quality });
      expect(() => unfinished.view(s.strategyKey, '[]')).toThrow();
    } finally { unfinished.free(); }
  });

  it('independently audits an open three-street game and keeps betting after a non-all-in call', () => {
    const game = structuredClone(reference.fixtures[0].game) as PostflopGameSpec;
    game.board=[0,5,10]; game.stacks=[10000,10000]; game.betting.maxRaises=1;
    game.ranges=[exactRange('AsAh:0.7,KsKh:0.3'),exactRange('QsQh:0.2,JsJh:0.8')];
    for (const grid of game.betting.streets) { grid.bets=[[{kind:'pot',basisPoints:5000}],[{kind:'pot',basisPoints:5000}]]; grid.raises=[[{kind:'pot',basisPoints:10000}],[{kind:'pot',basisPoints:10000}]]; }
    const result=native(game,128,true), oracle=audit(result.dump!);
    const session=new wasm.RiverSession(JSON.stringify({game}));
    try {
      session.step(64);session.step(64);const snapshot:RiverSnapshot=JSON.parse(session.check());expect(snapshot).toEqual(result.snapshot);expect(snapshot.quality.qualified).toBe(true);
      for(let p=0;p<2;p++){expect(snapshot.quality.profileValueBb[p]).toBeCloseTo(oracle.profile[p],8);expect(snapshot.quality.bestResponseValueBb[p]).toBeCloseTo(oracle.response[p],8);}
      const line=['wager:5000','call','card:1'];
      const turn:RiverView=JSON.parse(session.view(snapshot.strategyKey,JSON.stringify(line)));
      expect(turn.state.phase).toBe('decision');expect(turn.state.potBeforeStreet).toBe(20000);expect(turn.state.stacks).toEqual([5000,5000]);expect(turn.actions.length).toBeGreaterThan(1);
      const river:RiverView=JSON.parse(session.view(snapshot.strategyKey,JSON.stringify([...line,'check','check','card:2'])));
      expect(river.state.phase).toBe('decision');expect(river.state.board).toEqual([0,5,10,1,2]);expect(river.strategyKey).toBe(turn.strategyKey);
    }finally{session.free();}
  },120_000);

  it.each([false, true])('normalizes all-in runouts without fake betting (full support: %s)', (full) => {
    const game = benchmarkGame('turn-rainbow');
    game.board = [0, 5, 10, 23];
    game.ranges = full ? [exactRange('random'), exactRange('random')] : [exactRange('AsAh'), exactRange('KsKh')];
    game.stacks = [5000, 0]; game.streetBets = [0, 5000]; game.toAct = 0; game.acted = [false, true]; game.lastFullRaise = 5000;
    const session = new wasm.RiverSession(JSON.stringify({ game }));
    try {
      session.step(64); session.step(64);
      const snapshot: RiverSnapshot = JSON.parse(session.check()); expect(snapshot.quality.qualified).toBe(true);
      const chance: RiverView = JSON.parse(session.view(snapshot.strategyKey, '["call"]'));
      expect(chance.state.phase).toBe('chance'); expect(chance.actions).toEqual([]); expect(chance.rows).toEqual([]);
      expect(chance.chanceCards).toHaveLength(full ? 48 : 44);
      expect(chance.chanceCards.reduce((s, c) => s + c.probability!, 0)).toBeCloseTo(1, 12);
      for (const card of chance.chanceCards) {
        // Calling conditions the full range: its river marginal need not stay
        // uniform. A single fixed private deal always has 44 equal rivers.
        if (!full) expect(card.probability).toBeCloseTo(1 / 44, 12);
        const end: RiverView = JSON.parse(session.view(snapshot.strategyKey, JSON.stringify(['call', `card:${card.card}`])));
        expect(end.state.phase).toBe('showdown'); expect(end.actions).toEqual([]); expect(end.chanceCards).toEqual([]);
        expect(end.terminalValueBb![0] + end.terminalValueBb![1]).toBeCloseTo(snapshot.quality.startingPotBb, 8);
      }
      expect(() => session.view(snapshot.strategyKey, '["call","card:0"]')).toThrow();
      expect(() => session.view(snapshot.strategyKey, '["card:12"]')).toThrow();
      const fold: RiverView = JSON.parse(session.view(snapshot.strategyKey, '["fold"]')); expect(fold.state.phase).toBe('fold'); expect(fold.chanceCards).toEqual([]);
    } finally { session.free(); }
  }, 120_000);

  it('gives 48 equally likely public rivers for unconditioned full ranges', () => {
    const game = benchmarkGame('turn-rainbow'); game.ranges = [exactRange('random'), exactRange('random')];
    game.betting.includeAllIn = false;
    for (const grid of game.betting.streets) { grid.bets = [[], []]; grid.raises = [[], []]; }
    const session = new wasm.RiverSession(JSON.stringify({ game }));
    try {
      session.step(1); const snapshot: RiverSnapshot = JSON.parse(session.check()); expect(snapshot.quality.nashConvBb).toBeCloseTo(0, 10);
      const chance: RiverView = JSON.parse(session.view(snapshot.strategyKey, '["check","check"]'));
      expect(chance.chanceCards).toHaveLength(48);
      for (const card of chance.chanceCards) expect(card.probability).toBeCloseTo(1 / 48, 12);
    } finally { session.free(); }
  });

  it('normalizes both arrivals for full-support flop checkdowns, without future-card leakage',()=>{
    const game=benchmarkGame('flop-rainbow');game.potBeforeStreet=10000;game.ranges=[exactRange('random'),exactRange('random')];game.betting.includeAllIn=false;
    for(const grid of game.betting.streets){grid.bets=[[],[]];grid.raises=[[],[]];}
    const session=new wasm.RiverSession(JSON.stringify({game}));
    try{
      session.step(1);const snapshot:RiverSnapshot=JSON.parse(session.check());expect(snapshot.quality.qualified).toBe(true);
      snapshot.quality.profileValueBb.forEach(v=>expect(v).toBeCloseTo(5,9));expect(snapshot.quality.nashConvBb).toBeCloseTo(0,9);
      const first:RiverView=JSON.parse(session.view(snapshot.strategyKey,'["check","check"]'));expect(first.chanceCards).toHaveLength(49);first.chanceCards.forEach(c=>expect(c.probability).toBeCloseTo(1/49,12));
      const second:RiverView=JSON.parse(session.view(snapshot.strategyKey,'["check","check","card:1","check","check"]'));expect(second.chanceCards).toHaveLength(48);second.chanceCards.forEach(c=>expect(c.probability).toBeCloseTo(1/48,12));
      const river:RiverView=JSON.parse(session.view(snapshot.strategyKey,'["check","check","card:1","check","check","card:2"]'));expect(river.rows).toHaveLength(1081);expect(river.reachProbability).toBeCloseTo(1/(49*48),12);
    }finally{session.free();}
  },120_000);
});
