import { readFileSync } from 'node:fs';
import { gunzipSync } from 'node:zlib';
import { beforeAll, describe, expect, it } from 'vitest';
import { buildDeepSetup, type DeepSetupInput, type DeepSetupResult } from './deep-setup';
import { verifyFullRangeQualification } from './full-range-verification';
import { LiveRanges } from './live-ranges';
import * as wasm from './pkg/postflop_core.js';
import { validateRuntime, validateView } from './protocol';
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
  runtime: RiverRuntime;
  snapshot: RiverSnapshot;
  view: RiverView;
  afterCheck: RiverView;
}

const receipt: {
  schema: string;
  crossOriginIsolated: boolean;
  pending: boolean;
  error?: string;
  rows: Measurement[];
} = JSON.parse(gunzipSync(readFileSync('data/postflop/full-range-studies-2026-12-31.json.gz')).toString());

describe('production browser full-range study receipts', () => {
  beforeAll(() => wasm.initSync({ module: readFileSync('lib/postflop/pkg/postflop_core_bg.wasm') }));

  it('includes all four lines at both depths and one explicitly widened 3-bet range', () => {
    expect(receipt).toMatchObject({ schema: 'deep-hu-full-range-v2', pending: false, crossOriginIsolated: true });
    expect(receipt.error).toBeUndefined();
    expect(receipt.rows.map(row => row.setup)).toEqual([
      ...['single', 'threeBet', 'fourBet', 'fiveBet'].flatMap(line =>
        [100, 200].map(depth => ({ depth, line, board: 'Ac Jd 7h' }))),
      { depth: 200, line: 'threeBet', board: 'Ac Jd 7h', opponent: { seat: 0, evidence: { profile: 'lag' } } },
    ]);
  });

  it.each(receipt.rows)('qualifies $setup.depth BB $setup.line and preserves IP weights on check', row => {
    const { setup, game, metadata, runtime, options, snapshot, view, afterCheck } = row;
    expect(row.error).toBeUndefined();
    expect(row.visible).toBe(true);
    expect(row.trial).toBe(1);
    for (const ms of [row.setupMs, row.solveMs, row.navigationMs]) expect(ms).toBeGreaterThan(0);
    validateRuntime(runtime);
    expect(runtime.computeThreads).toBeGreaterThan(1);
    expect(options).toEqual({ targetPotFraction: 0.005, memoryBudgetBytes: 2 * 1024 ** 3 });
    const rebuilt = buildDeepSetup(setup);
    expect(game).toEqual(rebuilt.game);
    expect(metadata).toEqual(rebuilt.metadata);
    const reply = JSON.parse(wasm.postflop_request(JSON.stringify({ schemaVersion: 1, op: 'inspect', game }))) as CoreReply;
    if (!reply.ok) throw new Error(reply.error.message);
    verifyFullRangeQualification(setup, row, options, snapshot, reply.result, view);
    validateView(afterCheck, game, snapshot, ['check']);
    expect(afterCheck.state.toAct).toBe(1);
    const ranges = new LiveRanges(game);
    ranges.observe(view, 'check');
    const expected = new Map(ranges.publicRanges()[1].map(hand => [hand.comboKey, hand.weight]));
    expect(afterCheck.rows).toHaveLength(expected.size);
    for (const hand of afterCheck.rows) {
      const weight = expected.get(hand.comboKey)!;
      expect(Math.abs(hand.posteriorWeight - weight)).toBeLessThanOrEqual(1e-10 * weight);
    }
  });
});
