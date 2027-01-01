import { readFileSync } from 'node:fs';
import { gunzipSync } from 'node:zlib';
import { beforeAll, describe, expect, it } from 'vitest';
import { decodeSolverPlan } from './backend';
import { decisionReplayLimits } from './decision-worker-core';
import { buildDeepSetup, type DeepSetupInput } from './deep-setup';
import { verifyFullRangeSetup } from './full-range-verification';
import { LiveRanges } from './live-ranges';
import * as wasm from './pkg/postflop_core.js';
import { validateRuntime, validateSnapshot, validateView } from './protocol';
import type { CoreReply, CoreRequest, PostflopGameSpec, RiverOptions, RiverRuntime, RiverSnapshot, RiverView } from './types';

interface Fixture {
  caseId: string;
  setup: DeepSetupInput;
  expectedGameKey: string;
  comboCounts: [number, number];
  stacks: [number, number];
}

interface Measurement {
  caseId: string;
  trial: number;
  visible: boolean;
  error?: string;
  options: RiverOptions;
  solveMs: number;
  navigationMs: number;
  runtime: RiverRuntime;
  snapshot: RiverSnapshot;
  view: RiverView;
  afterCheck: RiverView;
}

interface Receipt {
  schema: string;
  sourceReceipt: string;
  solverUrl: string;
  repeats: number;
  timeoutMs: number;
  userAgent: string;
  hardwareConcurrency: number;
  crossOriginIsolated: boolean;
  pending: boolean;
  error?: string;
  fixtures: Fixture[];
  rows: Measurement[];
}

function readReceipt(name: string, date = '2026-12-31'): Receipt {
  return JSON.parse(gunzipSync(readFileSync(`data/postflop/${name}-${date}.json.gz`)).toString());
}

const learned = {
  series: readReceipt('expanded-learned'),
  narrow: readReceipt('expanded-learned-narrow'),
};
const conditioned = {
  series: readReceipt('expanded-conditioned', '2027-01-01'),
  narrow: readReceipt('expanded-conditioned-narrow', '2027-01-01'),
};
const controls = ['expanded-active', 'expanded-active-narrow', 'expanded-speed'].map(name => readReceipt(name));
const variants = [
  { initialization: 'learned', datasets: learned },
  { initialization: 'conditioned', datasets: conditioned, previous: learned },
];
const layouts = [
  { key: 'series', name: 'full series', expected: [
    '100-fiveBet', '100-fourBet', '100-threeBet', '100-single',
    '200-fiveBet', '200-fourBet', '200-threeBet', '200-single',
  ], expectedRepeats: 1 },
  { key: 'narrow', name: 'repeats', expected: ['100-fiveBet', '100-fourBet', '200-fiveBet'], expectedRepeats: 3 },
] as const;
const runs = variants.flatMap(({ initialization, datasets, previous }) => layouts.map(layout => ({
  ...layout, initialization, receipt: datasets[layout.key], series: datasets.series, previous: previous?.[layout.key],
})));
const standardTarget = 0.005;

function inspect(request: CoreRequest) {
  const reply = JSON.parse(wasm.postflop_request(JSON.stringify(request))) as CoreReply;
  if (!reply.ok) throw new Error(reply.error.message);
  return reply.result;
}

function expectRelative(actual: number, expected: number) {
  expect(Math.abs(actual - expected)).toBeLessThanOrEqual(1e-10 * Math.abs(expected));
}

function verifyPosterior(view: RiverView, expected: readonly { comboKey: number; weight: number }[]) {
  const weights = new Map(expected.map(({ comboKey, weight }) => [comboKey, weight]));
  for (const { comboKey, posteriorWeight } of view.rows) {
    expectRelative(posteriorWeight, weights.get(comboKey) ?? 0);
  }
}

function verifyTimings(row: Measurement) {
  const { runtime, solveMs, navigationMs } = row;
  validateRuntime(runtime);
  const phases = runtime.phases;
  if (!phases) throw new Error(`Missing phase timings for ${row.caseId}`);
  expect(phases.qualificationMs).toBeGreaterThan(0);
  for (const ms of [solveMs, navigationMs, runtime.elapsedMs]) {
    expect(Number.isFinite(ms) && ms > 0).toBe(true);
  }
  expect(runtime.elapsedMs).toBeLessThanOrEqual(solveMs + 0.1);
  expect(Object.values(phases).reduce((sum, ms) => sum + ms, 0)).toBeLessThanOrEqual(runtime.elapsedMs + 0.1);
  expect(runtime.allocatorPeakBytes).toBeGreaterThan(0);
  expect(runtime.wasmMemoryBytes).toBeGreaterThanOrEqual(runtime.allocatorPeakBytes);
  expect(runtime.wasmMemoryBytes).toBeLessThanOrEqual(row.options.memoryBudgetBytes);
}

function verifyQuality(row: Measurement, game: PostflopGameSpec) {
  const { snapshot, options, view } = row;
  validateSnapshot(snapshot, game, options, true);
  expect(options.targetPotFraction).toBe(standardTarget);
  const quality = snapshot.quality;
  const gains = quality.bestResponseValueBb.map((value, seat) => Math.max(0, value - quality.profileValueBb[seat]));
  expect(quality.responseGainBb).toEqual(gains);
  expect(quality.requestedTargetBb).toBe(quality.startingPotBb * standardTarget);
  expect(quality.nashConvBb).toBe(gains[0] + gains[1]);
  expect(quality.exploitabilityBb).toBe(quality.nashConvBb / 2);
  expect(quality.attainedPotFraction).toBe(quality.nashConvBb / quality.startingPotBb);
  expect(quality.attainedPotFraction).toBeLessThanOrEqual(standardTarget);
  const rootValue = view.rows.reduce((total, row) => total + row.posteriorWeight * (row.policyEvBb ?? 0), 0);
  expect(Math.abs(rootValue - quality.profileValueBb[0])).toBeLessThanOrEqual(1e-8 * (1 + quality.startingPotBb));
}

describe.each(runs)('browser $initialization expanded-tree speed receipt · $name', ({
  initialization, receipt, series, previous, expected, expectedRepeats,
}) => {
  const schedule = `wide-flop-${initialization}`;
  const algorithm = `exact-flop-turn-river-weighted-dcfr-${initialization}-v1`;
  beforeAll(() => wasm.initSync({ module: readFileSync('lib/postflop/pkg/postflop_core_bg.wasm') }));

  it('records a completed threaded Chrome series with a full chart game in each required pot', () => {
    expect(receipt).toMatchObject({
      schema: 'postflop-expanded-speed-v1',
      sourceReceipt: 'expanded-full-range-studies-2026-12-31.json.gz',
      pending: false,
      crossOriginIsolated: true,
    });
    expect(receipt.error).toBeUndefined();
    if (previous) expect(receipt.fixtures).toEqual(previous.fixtures);
    expect(receipt.userAgent).toMatch(/Chrome\//);
    expect(receipt.solverUrl).toMatch(/^\/_next\/static\/chunks\/[^/]+\.js$/);
    expect(Number.isSafeInteger(receipt.hardwareConcurrency) && receipt.hardwareConcurrency >= 4).toBe(true);
    expect(receipt.repeats).toBe(expectedRepeats);
    expect(Number.isSafeInteger(receipt.timeoutMs) && receipt.timeoutMs > 0).toBe(true);
    const cases = receipt.fixtures.map(({ caseId }) => caseId);
    expect(cases).toEqual(expected);
    expect(new Set(cases).size).toBe(cases.length);
    expect(receipt.rows.map(({ caseId, trial }) => [caseId, trial])).toEqual(
      Array.from({ length: receipt.repeats }, (_, index) => cases.map(caseId => [caseId, index + 1])).flat(),
    );
  });

  it.each(receipt.fixtures)('compares the complete weighted $caseId game to its published control', fixture => {
    const { caseId, setup, expectedGameKey } = fixture;
    const control = controls.find(report => report.fixtures.some(item => item.caseId === caseId));
    if (!control) throw new Error(`Missing published control for ${caseId}`);
    expect(fixture).toEqual(control.fixtures.find(item => item.caseId === caseId));
    const baseline = control.rows.find(row => row.caseId === caseId);
    if (!baseline) throw new Error(`Missing published control result for ${caseId}`);

    expect(setup.expanded).toBe(true);
    const { game } = buildDeepSetup(setup);
    const unexpandedInput = { ...setup, expanded: false };
    const unexpanded = buildDeepSetup(unexpandedInput);
    const support = verifyFullRangeSetup(unexpandedInput, unexpanded);
    expect(game.ranges).toEqual(unexpanded.game.ranges);
    expect(fixture.comboCounts).toEqual(support.comboCounts);
    expect(fixture.stacks).toEqual(game.stacks);

    const root = inspect({ schemaVersion: 1, op: 'inspect', game });
    const checked = inspect({ schemaVersion: 1, op: 'replay', game, events: [{ kind: 'action', id: 'check' }] });
    expect(root.gameKey).toBe(expectedGameKey);
    expect(checked.gameKey).toBe(expectedGameKey);
    expect(baseline.snapshot.gameKey).toBe(expectedGameKey);
    expect(baseline.snapshot.algorithm).not.toBe(algorithm);
    expect(baseline.error).toBeUndefined();
    expect(baseline.visible).toBe(true);
    verifyTimings(baseline);
    verifyQuality(baseline, game);

    const { nodes, geometryNodes, boardContexts, boardKernels, comboActionCells } = baseline.snapshot;
    const trials = receipt.rows.filter(row => row.caseId === caseId);
    expect(trials).toHaveLength(receipt.repeats);
    const first = series.rows.find(row => row.caseId === caseId)!;
    expect(new Set(trials.map(row => row.snapshot.strategyKey))).toEqual(new Set([first.snapshot.strategyKey]));
    for (const row of trials) {
      const { snapshot, options, view, afterCheck, runtime } = row;
      expect(row.error).toBeUndefined();
      expect(row.visible).toBe(true);
      expect(options).toEqual(baseline.options);
      expect(snapshot).toMatchObject({
        algorithm, gameKey: expectedGameKey, nodes, geometryNodes, boardContexts, boardKernels, comboActionCells,
      });
      expect(snapshot.strategyKey).not.toBe(baseline.snapshot.strategyKey);
      if (previous) {
        const previousTrial = previous.rows.find(item => item.caseId === caseId && item.trial === row.trial);
        if (!previousTrial) throw new Error(`Missing learned result for ${caseId} trial ${row.trial}`);
        expect(previousTrial.snapshot.gameKey).toBe(snapshot.gameKey);
        expect(previousTrial.snapshot.strategyKey).not.toBe(snapshot.strategyKey);
        expect(previousTrial.options).toEqual(options);
      }
      verifyTimings(row);
      verifyQuality(row, game);
      validateView(view, game, snapshot, []);
      validateView(afterCheck, game, snapshot, ['check']);
      expect(view).toMatchObject({ actions: root.actions, state: root.state, zeroReach: false });
      expectRelative(view.reachProbability, 1);
      expect(afterCheck).toMatchObject({ actions: checked.actions, state: checked.state });
      for (const { probabilities } of [...view.rows, ...afterCheck.rows]) {
        const residual = Math.abs(1 - probabilities.reduce((sum, p) => sum + p, 0));
        expect(residual).toBeLessThanOrEqual(snapshot.quality.probabilityResidual + 4 * Number.EPSILON);
      }

      verifyPosterior(view, support.rootPosterior);
      const checkIndex = view.actions.findIndex(action => action.id === 'check');
      const checkReach = view.rows.reduce((sum, item) => sum + item.posteriorWeight * item.probabilities[checkIndex], 0);
      expectRelative(afterCheck.reachProbability, checkReach);
      const ranges = new LiveRanges(game);
      ranges.observe(view, 'check');
      verifyPosterior(afterCheck, ranges.publicRanges()[1]);

      const lanes = runtime.computeThreads;
      if (lanes === undefined || lanes === 1) throw new Error(`Missing threaded lanes for ${caseId}`);
      expect(lanes).toBe(baseline.runtime.computeThreads);
      expect(lanes).toBeLessThanOrEqual(receipt.hardwareConcurrency);
      const replay = decisionReplayLimits({
        game, snapshot, options, retainedMemoryBytes: 0, computeThreads: lanes,
        actor: 0, path: [], comboKey: view.rows[0].comboKey,
      });
      expect(replay).toMatchObject({ lanes, schedule });
      // Preflight the measured schedule explicitly. Browser dispatch can choose a faster schedule.
      const plan = decodeSolverPlan(
        wasm.postflop_solver_plan(JSON.stringify({ game, options, trainingSchedule: schedule }), lanes), lanes,
      );
      expect(plan).toMatchObject({
        fits: true, gameKey: expectedGameKey, workerThreads: lanes, estimatedPeakBytes: snapshot.estimatedPeakBytes,
      });
    }
  });
});
