import { readFileSync } from 'node:fs';
import { gunzipSync } from 'node:zlib';
import { beforeAll, describe, expect, it } from 'vitest';
import { assessDecisionCheck, type DecisionCheckRequest } from './decision-check';
import { decisionReplayLimits, type DecisionReplayInput, type DecisionReplayObservation } from './decision-worker-core';
import type { DeepSetupInput, DeepSetupMetadata } from './deep-setup';
import * as wasm from './pkg/postflop_core.js';
import { validatePinnedSnapshot, validateRuntime, validateSnapshot, validateView } from './protocol';
import type { CoreReply, PostflopGameSpec, RiverOptions, RiverRuntime, RiverSnapshot } from './types';

// Frozen v1 request payloads preserve replay coverage after removal of the sampler.
const archive: { setup: DeepSetupInput; metadata: DeepSetupMetadata; game: PostflopGameSpec }[] =
  JSON.parse(gunzipSync(readFileSync('data/postflop/deep-inputs-v1.json.gz')).toString());
function archivedInput(setup: DeepSetupInput) {
  const archived = archive.find(row => JSON.stringify(row.setup) === JSON.stringify(setup));
  if (!archived) throw new Error('Missing historical game');
  return archived;
}

interface Replay {
  elapsedMs: number;
  observations: DecisionReplayObservation[];
}

interface Measurement {
  trial: number;
  visible: boolean;
  error?: string;
  setup: DeepSetupInput;
  metadata: DeepSetupMetadata;
  options: RiverOptions;
  request: DecisionCheckRequest;
  setupMs: number;
  solveMs: number;
  runtime: RiverRuntime;
  snapshot: RiverSnapshot;
  check: Replay;
}

const report: {
  schema: string;
  crossOriginIsolated: boolean;
  pending: boolean;
  error?: string;
  rows: Measurement[];
  river: Replay & { input: DecisionReplayInput };
} = JSON.parse(gunzipSync(readFileSync('data/postflop/deep-studies-2026-12-31.json.gz')).toString());

function verifyCheck(input: DecisionReplayInput, check: Replay) {
  const { game, options, snapshot, path } = input;
  validateSnapshot(snapshot, game, options, true);
  expect(options.targetPotFraction).toBe(0.005);
  const limits = decisionReplayLimits(input);
  expect(check.elapsedMs).toBeGreaterThan(0);
  expect(check.observations).toHaveLength(3);
  validatePinnedSnapshot(check.observations[0].snapshot, snapshot);
  for (const sample of check.observations) {
    validateSnapshot(sample.snapshot, game, limits.options, true);
    validateView(sample.view, game, sample.snapshot, path);
    expect(sample.snapshot.quality.attainedPotFraction).toBeLessThanOrEqual(0.005);
    expect(sample.snapshot.iterations).toBeLessThanOrEqual(limits.maximumIterations);
    expect((sample.snapshot.iterations - snapshot.iterations) % limits.interval).toBe(0);
  }
  const { comboKey, actor } = input;
  return assessDecisionCheck({ comboKey, actor, path }, check.observations);
}

describe('archived v1 deep HU production browser measurements', () => {
  beforeAll(() => wasm.initSync({ module: readFileSync('lib/postflop/pkg/postflop_core_bg.wasm') }));
  it('checks each frozen game against its core identity, qualified views and replay budgets', () => {
    expect(report).toMatchObject({ schema: 'deep-hu-browser-v1', pending: false, crossOriginIsolated: true });
    expect(report.error).toBeUndefined();
    const trials = new Map<string, Set<number>>();
    const flags = new Map<string, number>();
    for (const row of report.rows) {
      expect(row.error).toBeUndefined();
      expect(row.visible).toBe(true);
      expect(row.setupMs).toBeGreaterThan(0);
      expect(row.solveMs).toBeGreaterThan(0);
      const key = JSON.stringify(row.setup);
      const ids = trials.get(key) ?? new Set<number>();
      expect(ids.has(row.trial)).toBe(false);
      ids.add(row.trial);
      trials.set(key, ids);
      const { game, metadata } = archivedInput(row.setup);
      expect(row.metadata).toEqual(metadata);
      if (row.trial === 1) {
        const inspected = JSON.parse(wasm.postflop_request(JSON.stringify({ schemaVersion: 1, op: 'inspect', game }))) as CoreReply;
        expect(inspected).toMatchObject({ ok: true, result: { gameKey: row.snapshot.gameKey } });
      }
      validateRuntime(row.runtime);
      expect(row.runtime.computeThreads).toBeGreaterThan(1);
      const { runtime, request, options, snapshot } = row;
      const result = verifyCheck({ ...request, game, options, snapshot, computeThreads: runtime.computeThreads,
        retainedMemoryBytes: Math.max(runtime.wasmMemoryBytes, runtime.allocatorPeakBytes) + 8 * 1024 * 1024 }, row.check);
      expect(result.status).not.toBe('unverified');
      for (const reason of result.reasons) flags.set(reason, (flags.get(reason) ?? 0) + 1);
    }
    expect(trials.size).toBe(14);
    expect(Object.fromEntries(flags)).toEqual({ 'action-ev-drift': 3, 'frequency-drift': 6 });
    for (const ids of trials.values()) expect([...ids].sort()).toEqual([1, 2, 3]);
  });

  it('distinguishes assumed widening and supported widening from sparse evidence', () => {
    const cases = report.rows.filter(row => row.setup.depth === 200 && row.setup.line === 'threeBet' && row.trial === 1);
    const baseline = cases.find(row => !row.setup.opponent)!;
    const lag = cases.find(row => row.setup.opponent && 'profile' in row.setup.opponent.evidence)!;
    const observed = (taken: number) => cases.find(row => {
      const read = row.setup.opponent?.evidence;
      return read && 'taken' in read && read.taken === taken;
    })!;
    const wide = observed(80), sparse = observed(7);
    expect(sparse.metadata.adjustment).toMatchObject({ status: 'baseline', evidence: { taken: 7, opportunities: 19 } });
    expect(sparse.snapshot.gameKey).toBe(baseline.snapshot.gameKey);
    expect(lag.metadata.adjustment).toMatchObject({ status: 'wider', evidence: { profile: 'lag' } });
    expect(wide.metadata.adjustment).toMatchObject({ status: 'wider', evidence: { taken: 80, opportunities: 200 } });
    expect(wide.snapshot.gameKey).not.toBe(baseline.snapshot.gameKey);
    expect(wide.snapshot.gameKey).toBe(lag.snapshot.gameKey);
    const before = archivedInput(baseline.setup).game.ranges;
    const after = archivedInput(wide.setup).game.ranges;
    expect(after[0]).not.toEqual(before[0]);
    expect(after[1]).toEqual(before[1]);
  });

  it('flags the isolated K7 river decision despite the original overall qualification', () => {
    const result = verifyCheck(report.river.input, report.river);
    expect(result.request.comboKey).toBe(1057);
    expect(result.checkpoints.map(row => row.iterations)).toEqual([200, 232, 264]);
    expect(result.status).toBe('outside-tolerance');
    expect(result.reasons).toContain('local-regret');
    const call = result.actions.find(action => action.actionId === 'call')!;
    expect(call.values[0].evBb).toBeCloseTo(-0.415, 3);
    expect(call.values[2].evBb).toBeCloseTo(0.254, 3);
  });
});
