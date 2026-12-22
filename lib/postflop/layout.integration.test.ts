import { readFileSync, writeFileSync } from 'node:fs';
import { spawnSync } from 'node:child_process';
import { afterAll, beforeAll, describe, expect, it } from 'vitest';
import * as wasm from './pkg/postflop_core.js';
import { benchmarkGame } from './fixtures';
import { decodeSolverPlan, type ComputeLanes } from './backend';
import benchmark from '@/data/postflop/benchmark-v1.json';
import reference from '@/data/postflop/reference-v1.json';
import type { PostflopGameSpec, RiverSnapshot } from './types';

const options = { targetPotFraction: 0.005, memoryBudgetBytes: 2_000_000_000 };
const report = { options, plans: [] as unknown[], allocated: [] as unknown[] };
function native(request: unknown, args: string[] = []) {
  const result = spawnSync('postflop-core/target/release/river', args, {
    input: JSON.stringify(request), encoding: 'utf8', maxBuffer: 32 * 1024 * 1024, timeout: 120_000,
    env: { ...process.env, RAYON_NUM_THREADS: '1' },
  });
  if (result.error) throw result.error;
  expect(result.status, result.stderr).toBe(0);
  return JSON.parse(result.stdout);
}

describe.runIf(process.env.POSTFLOP_CORE_PARITY === '1')('bounded exact-layout execution', () => {
  beforeAll(() => wasm.initSync({ module: readFileSync('lib/postflop/pkg/postflop_core_bg.wasm') }));
  afterAll(() => {
    if (process.env.POSTFLOP_LAYOUT_REPORT) writeFileSync(process.env.POSTFLOP_LAYOUT_REPORT, `${JSON.stringify(report, null, 2)}\n`);
  });
  it.each([32, 33, 128, 129, 256, 257])('keeps runout memory caps and replay plans distinct at %i hands', width => {
    const game = structuredClone(reference.fixtures[0].game) as PostflopGameSpec;
    game.board = [48, 37, 26];
    // The first 257 triangular keys all use cards below the lowest public card.
    const range = Array.from({ length: width }, (_, comboKey) => ({ comboKey, weight: 1 }));
    game.ranges = [range.slice(0, 32), range];
    function peak(trainingSchedule: string) {
      const request = { game, options, trainingSchedule };
      const plan = decodeSolverPlan(wasm.postflop_solver_plan(JSON.stringify(request), 10), 10);
      expect(native(request, ['--solve-plan', '10'])).toEqual({ ok: true, result: { plan } });
      expect(plan.maximumPrivateRows).toBe(width);
      return plan.estimatedPeakBytes;
    }
    const base = peak('wide-flop');
    const original = peak('wide-flop-runout');
    const dense = peak('wide-flop-dense');
    const extended = peak('wide-flop-extended');
    if (width === 32) expect(original).toBeGreaterThan(base);
    else expect(original).toBe(base);
    if (width <= 128) expect(dense).toBeGreaterThan(base);
    else expect(dense).toBe(base);
    if (width <= 128) expect(extended).toBe(dense);
    else if (width <= 256) expect(extended).toBeGreaterThan(base);
    else expect(extended).toBe(base);
  });
  it('matches allocation-free native/WASM preflights across every frozen case and lane count', () => {
    for (const fixture of benchmark.cases) for (const lanes of [0, 4, 8, 10] as ComputeLanes[]) {
      const request = { game: benchmarkGame(fixture.id), options };
      const plan = decodeSolverPlan(wasm.postflop_solver_plan(JSON.stringify(request), lanes), lanes);
      expect(native(request, ['--solve-plan', String(lanes)])).toEqual({ ok: true, result: { plan } });
      report.plans.push({ id: fixture.id, ...plan });
    }
  });
  it.each([
    ['flop-trips', 'a3b384500d653be945953c31ec1544a96df190ca50ff518006efe36e9da4eb08'],
    ['turn-two-tone', 'ef39592c8341e5f9507368df8badaa0b2a2cf04a50a2d22879d4e9f4f1c3297a'],
    ['turn-paired', '21878b09db4bfdf8930bcbcf9bd954107d3aca133ae970472b197b39c479e203'],
  ])('retains the original 16-update policy and quality on %s', (id, key) => {
    const game = benchmarkGame(id), request = { game, options };
    const session = new wasm.RiverSession(JSON.stringify(request));
    try {
      session.step(16);
      const snapshot: RiverSnapshot = JSON.parse(session.check());
      expect(snapshot.strategyKey).toBe(key);
      expect(snapshot).toEqual(native({ ...request, iterations: 16 }).result.snapshot);
    } finally { session.free(); }
  }, 120_000);
  it.each(['turn-monotone', 'flop-connected'])('fits %s without removing hands/actions or exceeding its bound', id => {
    const request = { game: benchmarkGame(id), options }, encoded = JSON.stringify(request);
    const plan = decodeSolverPlan(wasm.postflop_solver_plan(encoded, 0), 0);
    expect(plan.fits).toBe(true);
    wasm.postflop_reset_allocation_peak();
    const baseline = JSON.parse(wasm.postflop_allocation_stats()).liveBytes;
    const session = new wasm.RiverSession(encoded);
    try {
      session.step(1);
      const snapshot: RiverSnapshot = JSON.parse(session.check());
      expect(snapshot.gameKey).toBe(plan.gameKey);
      expect(snapshot.estimatedPeakBytes).toBe(plan.estimatedPeakBytes);
      expect(snapshot.comboActionCells).toBeLessThanOrEqual(plan.comboActionCellsUpperBound);
      expect(JSON.parse(wasm.postflop_allocation_stats()).peakBytes - baseline).toBeLessThanOrEqual(plan.estimatedPeakBytes);
      expect(snapshot.quality.probabilityResidual).toBeLessThanOrEqual(1e-12);
      report.allocated.push({ id, plan, snapshot, allocatorPeakBytes: JSON.parse(wasm.postflop_allocation_stats()).peakBytes,
        baselineLiveBytes: baseline, note: 'One exact update/check only; not time-to-qualified-policy evidence' });
      // This is a one-update layout check, not a time-to-qualified claim.
    } finally { session.free(); }
  }, 120_000);
  it('rejects oversized trees before policy allocation and rejects invalid lane counts', () => {
    const request = JSON.stringify({ game: benchmarkGame('flop-monotone'), options });
    const before = JSON.parse(wasm.postflop_allocation_stats()).liveBytes;
    expect(() => new wasm.RiverSession(request)).toThrow(/memory-budget/);
    expect(JSON.parse(wasm.postflop_allocation_stats()).liveBytes - before).toBeLessThan(1_000_000);
    expect(JSON.parse(wasm.postflop_solver_plan(request, 3))).toMatchObject({ ok: false, error: { code: 'threads' } });
  });
  it('native checkpoints do not change the final average, and malformed schedules fail closed', () => {
    const request = { game: reference.fixtures[0].game as PostflopGameSpec, options, iterations: 8 };
    const whole = native(request), checked = native({ ...request, checkpoints: [1, 3, 8] });
    expect(checked.result.snapshot).toEqual(whole.result.snapshot);
    expect(checked.result.view).toEqual(whole.result.view);
    expect(checked.result.checks.map((v: { snapshot: RiverSnapshot }) => v.snapshot.iterations)).toEqual([1, 3, 8]);
    for (const checkpoints of [[], [0, 8], [4, 4, 8], [8, 4], [1, 7], ['8']]) {
      expect(native({ ...request, checkpoints })).toMatchObject({ ok: false, error: { code: 'checkpoints' } });
    }
    expect(native(request, ['--solve-plan', '3'])).toMatchObject({ ok: false, error: { code: 'threads' } });
  });
});
