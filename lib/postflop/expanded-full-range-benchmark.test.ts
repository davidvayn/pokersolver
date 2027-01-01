import { readFileSync } from 'node:fs';
import { gunzipSync } from 'node:zlib';
import { beforeAll, describe, expect, it } from 'vitest';
import { buildDeepSetup, type DeepSetupInput, type DeepSetupResult } from './deep-setup';
import { verifyFullRangeExpandedQualification } from './full-range-verification';
import * as wasm from './pkg/postflop_core.js';
import { validateRuntime } from './protocol';
import { deepStudyBudget } from './session';
import type { CoreReply, RiverOptions, RiverRuntime, RiverSnapshot, RiverView } from './types';

interface Measurement extends Omit<DeepSetupResult, 'draft'> {
  setup: DeepSetupInput;
  trial: number;
  visible: boolean;
  error?: string;
  options: RiverOptions;
  setupMs: number;
  solveMs: number;
  navigationMs: number;
  allViewsMs: number;
  runtime: RiverRuntime;
  snapshot: RiverSnapshot;
  view: RiverView;
  actionViews: RiverView[];
}

const receipt: {
  schema: string;
  crossOriginIsolated: boolean;
  pending: boolean;
  error?: string;
  rows: Measurement[];
} = JSON.parse(gunzipSync(readFileSync('data/postflop/expanded-full-range-studies-2026-12-31.json.gz')).toString());

describe('production browser adaptive full-range study receipts', () => {
  beforeAll(() => wasm.initSync({ module: readFileSync('lib/postflop/pkg/postflop_core_bg.wasm') }));

  it('covers all four lines at both depths plus wider OOP and IP ranges', () => {
    expect(receipt).toMatchObject({ schema: 'deep-hu-expanded-v3', pending: false, crossOriginIsolated: true });
    expect(receipt.error).toBeUndefined();
    expect(receipt.rows.map(row => row.setup)).toEqual([
      ...['single', 'threeBet', 'fourBet', 'fiveBet'].flatMap(line =>
        [100, 200].map(depth => ({ depth, line, board: 'Ac Jd 7h', expanded: true }))),
      { depth: 200, line: 'threeBet', board: 'Ac Jd 7h', expanded: true, opponent: { seat: 0, evidence: { profile: 'lag' } } },
      { depth: 200, line: 'single', board: '2h 2d 2c', expanded: true, opponent: { seat: 1, evidence: { profile: 'lag' } } },
    ]);
  });

  it.each(receipt.rows)('qualifies $setup.depth BB $setup.line and verifies each nonjam flop branch', row => {
    const { setup, game, metadata, runtime, options, snapshot, view, actionViews } = row;
    expect(row.error).toBeUndefined();
    expect(row.visible).toBe(true);
    expect(row.trial).toBe(1);
    for (const ms of [row.setupMs, row.solveMs, row.navigationMs]) expect(ms).toBeGreaterThan(0);
    expect(row.allViewsMs).toBeGreaterThanOrEqual(row.navigationMs);
    validateRuntime(runtime);
    expect(runtime.computeThreads).toBeGreaterThan(1);
    const budget = deepStudyBudget(metadata);
    expect(options).toEqual({ targetPotFraction: 0.005, memoryBudgetBytes: budget });
    expect(Math.max(snapshot.estimatedPeakBytes, runtime.allocatorPeakBytes, runtime.wasmMemoryBytes)).toBeLessThanOrEqual(budget);
    expect(snapshot.algorithm).toBe('exact-flop-turn-river-weighted-dcfr-selective-v1');
    const rebuilt = buildDeepSetup(setup);
    expect(game).toEqual(rebuilt.game);
    expect(metadata).toEqual(rebuilt.metadata);
    expect(game.ranges).toEqual(buildDeepSetup({ ...setup, expanded: false }).game.ranges);
    const reply = JSON.parse(wasm.postflop_request(JSON.stringify({ schemaVersion: 1, op: 'inspect', game }))) as CoreReply;
    if (!reply.ok) throw new Error(reply.error.message);
    verifyFullRangeExpandedQualification(setup, row, options, snapshot, reply.result, view, actionViews);
  });
});
