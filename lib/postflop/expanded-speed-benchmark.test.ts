import { readFileSync } from 'node:fs';
import { gunzipSync } from 'node:zlib';
import { beforeAll, describe, expect, it } from 'vitest';
import { chooseWorkerPlan, decodeSolverPlan } from './backend';
import { decisionReplayLimits } from './decision-worker-core';
import { buildDeepSetup, type DeepSetupInput } from './deep-setup';
import { verifyFullRangeSetup } from './full-range-verification';
import { LiveRanges } from './live-ranges';
import * as wasm from './pkg/postflop_core.js';
import { validateRuntime, validateSnapshot, validateView } from './protocol';
import type { CoreReply, CoreRequest, CoreSize, PostflopGameSpec, RiverOptions, RiverRuntime, RiverSnapshot, RiverView } from './types';

interface SourceMeasurement {
  setup: DeepSetupInput;
  game: PostflopGameSpec;
  options: RiverOptions;
  solveMs: number;
  snapshot: RiverSnapshot;
  view: RiverView;
  actionViews: RiverView[];
}

interface Fixture {
  caseId: string;
  setup: DeepSetupInput;
  sourceGameKey: string;
  expectedGameKey: string;
  sourceStrategyKey: string;
  sourceSolveMs: number;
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

function readReceipt<T>(file: string): T {
  return JSON.parse(gunzipSync(readFileSync(`data/postflop/${file}.json.gz`)).toString());
}

const archived = readReceipt<{ rows: SourceMeasurement[] }>('expanded-full-range-studies-2026-12-31');
const receipt = readReceipt<{
  schema: string;
  sourceReceipt: string;
  solverUrl: string;
  repeats: number;
  timeoutMs: number;
  crossOriginIsolated: boolean;
  pending: boolean;
  error?: string;
  userAgent: string;
  hardwareConcurrency: number;
  fixtures: Fixture[];
  rows: Measurement[];
}>('expanded-speed-2026-12-31');

const shallowControl = readReceipt<typeof receipt>('expanded-speed-25bb-before-2026-12-31');

// The first two runs exercised active on all trees. The final two use
// production dispatch, including the original policies on wide single raises.
const activeRuns = [
  { file: 'trial-', cases: ['100-single', '200-single', '100-threeBet', '100-fourBet'], repeats: 1, experiment: true },
  { file: 'shallow-', cases: ['200-fiveBet', '200-fourBet'], repeats: 1, experiment: true },
  { file: '', cases: ['100-single', '200-single', '100-threeBet', '100-fourBet', '200-fourBet', '200-threeBet'], repeats: 1, experiment: false },
  { file: 'narrow-', cases: ['100-fourBet', '200-fiveBet'], repeats: 3, experiment: false },
].map(run => ({ ...run, report: readReceipt<typeof receipt>(`expanded-active-${run.file}2026-12-31`) }));

const STANDARD = 0.005;
const CASES = [
  '100-single', '200-single', '100-threeBet', '200-threeBet', '100-fourBet', '200-fourBet',
  '100-fiveBet', '200-fiveBet', '200-threeBet-lag', '200-single-lag', '25-single-100', '25-single-200',
];

function sourceCaseId(setup: DeepSetupInput) {
  return `${setup.depth}-${setup.line}${setup.opponent ? '-lag' : ''}`;
}

function shallowGame(source: PostflopGameSpec): PostflopGameSpec {
  expect(source.potBeforeStreet).toBe(5000);
  expect(source.unitsPerBb).toBe(1000);
  expect(source.stacks[0]).toBe(source.stacks[1]);
  expect(source.betting.includeAllIn).toBe(false);
  const stacks: PostflopGameSpec['stacks'] = [22500, 22500];
  const replaceEffectiveJam = (size: CoreSize): CoreSize =>
    size.kind === 'to' && size.chips === source.stacks[0] ? { ...size, chips: stacks[0] } : size;
  const streets = source.betting.streets.map(({ bets, raises }) => ({
    bets: [bets[0].map(replaceEffectiveJam), bets[1].map(replaceEffectiveJam)],
    raises: [raises[0].map(replaceEffectiveJam), raises[1].map(replaceEffectiveJam)],
  })) as PostflopGameSpec['betting']['streets'];
  return { ...source, stacks, betting: { ...source.betting, streets } };
}

function inspect(request: CoreRequest) {
  const reply = JSON.parse(wasm.postflop_request(JSON.stringify(request))) as CoreReply;
  if (!reply.ok) throw new Error(reply.error.message);
  return reply.result;
}

function verifyPosterior(view: RiverView, expected: readonly { comboKey: number; weight: number }[]) {
  const weights = new Map(expected.map(({ comboKey, weight }) => [comboKey, weight]));
  for (const { comboKey, posteriorWeight } of view.rows) {
    const weight = weights.get(comboKey) ?? 0;
    expect(Math.abs(posteriorWeight - weight)).toBeLessThanOrEqual(1e-10 * weight);
  }
}

describe('production browser expanded-tree speed receipt', () => {
  beforeAll(() => wasm.initSync({ module: readFileSync('lib/postflop/pkg/postflop_core_bg.wasm') }));

  it('records all archived expanded games and both 25 BB replays', () => {
    expect(shallowControl).toMatchObject({ schema: 'postflop-expanded-speed-v1', pending: false, crossOriginIsolated: true });
    expect(shallowControl.error).toBeUndefined();
    expect(shallowControl.rows.map(row => row.caseId)).toEqual(['25-single-100', '25-single-200']);
    expect(shallowControl.fixtures).toEqual(receipt.fixtures.filter(f => f.caseId.startsWith('25-')));
    expect(receipt).toMatchObject({ schema: 'postflop-expanded-speed-v1', pending: false, crossOriginIsolated: true });
    expect(receipt.sourceReceipt).toBe('expanded-full-range-studies-2026-12-31.json.gz');
    expect(receipt.solverUrl).toMatch(/^\/_next\/static\/chunks\/[^/]+\.js$/);
    expect(Number.isSafeInteger(receipt.repeats) && receipt.repeats > 0).toBe(true);
    expect(Number.isSafeInteger(receipt.timeoutMs) && receipt.timeoutMs > 0).toBe(true);
    expect(receipt.error).toBeUndefined();
    expect(receipt.userAgent).toMatch(/Chrome\//);
    expect(Number.isSafeInteger(receipt.hardwareConcurrency) && receipt.hardwareConcurrency >= 4).toBe(true);
    expect(receipt.fixtures.map(fixture => fixture.caseId).sort()).toEqual([...CASES].sort());
    expect([...new Set(receipt.rows.map(row => row.caseId))].sort()).toEqual([...CASES].sort());
    expect(new Set(receipt.rows.map(row => `${row.caseId}:${row.trial}`)).size).toBe(receipt.rows.length);
  });

  it.each(activeRuns)('checks the complete browser run for expanded-active-$file', ({ report, cases, repeats }) => {
    expect(report).toMatchObject({
      schema: receipt.schema, sourceReceipt: receipt.sourceReceipt, pending: false, crossOriginIsolated: true, repeats,
    });
    expect(report.error).toBeUndefined();
    expect(report.userAgent).toMatch(/Chrome\//);
    expect(report.solverUrl).toMatch(/^\/_next\/static\/chunks\/[^/]+\.js$/);
    expect(report.fixtures).toEqual(cases.map(id => receipt.fixtures.find(f => f.caseId === id)));
    expect(report.rows.map(row => [row.caseId, row.trial])).toEqual(
      Array.from({ length: repeats }, (_, i) => cases.map(id => [id, i + 1])).flat(),
    );
    for (const id of cases) {
      const keys = report.rows.filter(row => row.caseId === id).map(row => row.snapshot.strategyKey);
      expect(new Set(keys).size).toBe(1);
    }
  });

  it.each(receipt.fixtures)('preserves the full conditional game, qualifies and records timings for $caseId', fixture => {
    const { caseId, setup } = fixture;
    const archivedCaseId = sourceCaseId(setup);
    const isShallow = caseId === `25-single-${setup.depth}`;
    if (isShallow) {
      expect(setup.line).toBe('single');
      expect(setup.opponent).toBeUndefined();
    } else {
      expect(caseId).toBe(archivedCaseId);
    }
    const source = archived.rows.find(row => sourceCaseId(row.setup) === archivedCaseId);
    if (!source) throw new Error(`No archived measurement for ${archivedCaseId}`);
    expect(source.setup).toEqual(setup);
    expect(fixture.sourceGameKey).toBe(source.snapshot.gameKey);
    expect(fixture.sourceStrategyKey).toBe(source.snapshot.strategyKey);
    expect(fixture.sourceSolveMs).toBe(source.solveMs);
    expect(setup.expanded).toBe(true);
    expect('seed' in setup || 'support' in setup).toBe(false);

    const baselineInput = { ...setup, expanded: false };
    const baseline = buildDeepSetup(baselineInput);
    const support = verifyFullRangeSetup(baselineInput, baseline);
    expect(source.game.ranges).toEqual(baseline.game.ranges);
    expect(fixture.comboCounts).toEqual(support.comboCounts);
    expect(source.game.betting.maxRaises).toBe(1);
    const game = isShallow ? shallowGame(source.game) : source.game;
    expect(fixture.stacks).toEqual(game.stacks);
    expect(game.ranges).toEqual(source.game.ranges);
    expect(game.potBeforeStreet).toBe(source.game.potBeforeStreet);

    const root = inspect({ schemaVersion: 1, op: 'inspect', game });
    const checked = inspect({ schemaVersion: 1, op: 'replay', game, events: [{ kind: 'action', id: 'check' }] });
    expect(root.gameKey).toBe(fixture.expectedGameKey);
    expect(checked.gameKey).toBe(root.gameKey);
    if (isShallow) {
      expect(root.gameKey).not.toBe(source.snapshot.gameKey);
      const facingOverbet = inspect({ schemaVersion: 1, op: 'replay', game, events: [{ kind: 'action', id: 'wager:7500' }] });
      expect(facingOverbet.actions.map(action => [action.id, action.allIn])).toEqual([
        ['fold', false], ['call', false], ['wager:17500', false], ['wager:22500', true],
      ]);
    } else {
      expect(root.gameKey).toBe(source.snapshot.gameKey);
    }

    const trials = receipt.rows.filter(row => row.caseId === caseId);
    expect(trials).toHaveLength(receipt.repeats);
    expect(trials.map(row => row.trial)).toEqual(trials.map((_, index) => index + 1));
    const control = shallowControl.rows.filter(row => row.caseId === caseId);
    expect(control).toHaveLength(isShallow ? 1 : 0);
    // Include every new measurement in the same full-game, probability,
    // posterior, timing and exact best-response checks as the original runs.
    const extra = activeRuns.flatMap(run => run.report.rows.filter(row => row.caseId === caseId));
    for (const row of [...trials, ...control, ...extra]) {
      const { snapshot, options, runtime, view, afterCheck } = row;
      expect(row.error).toBeUndefined();
      expect(row.visible).toBe(true);
      expect(options).toEqual(source.options);
      expect(options.targetPotFraction).toBe(STANDARD);
      validateSnapshot(snapshot, game, options, true);
      expect(snapshot.gameKey).toBe(root.gameKey);
      const run = activeRuns.find(candidate => candidate.report.rows.includes(row));
      if (run) {
        const { report, experiment } = run;
        const selected = chooseWorkerPlan((lanes, trainingSchedule) => decodeSolverPlan(
          wasm.postflop_solver_plan(JSON.stringify({ game, options, trainingSchedule }), lanes), lanes,
        ), game, options, report.crossOriginIsolated, report.hardwareConcurrency);
        const schedule = experiment ? 'wide-flop-active' : selected.schedule;
        if (!schedule) throw new Error(`Missing training schedule for ${caseId}`);
        const plan = experiment ? decodeSolverPlan(wasm.postflop_solver_plan(JSON.stringify({
          game, options, trainingSchedule: schedule,
        }), 10), 10) : selected.plan;
        expect(plan).toMatchObject({ fits: true, gameKey: root.gameKey, workerThreads: runtime.computeThreads });
        expect(snapshot.estimatedPeakBytes).toBe(plan.estimatedPeakBytes);
        expect(decisionReplayLimits({
          game, snapshot, options, retainedMemoryBytes: 0, computeThreads: runtime.computeThreads,
          actor: 0, path: [], comboKey: view.rows[0].comboKey,
        }).schedule).toBe(schedule);
        if (!experiment && setup.line === 'single') {
          const previous = readReceipt<typeof receipt>('expanded-speed-pair-2026-12-31').rows.find(r => r.caseId === caseId)!;
          expect(snapshot.strategyKey).toBe(previous.snapshot.strategyKey);
          expect(snapshot.quality).toEqual(previous.snapshot.quality);
        } else {
          expect(schedule).toBe('wide-flop-active');
        }
      } else {
        expect(snapshot.algorithm).toBe(control.includes(row)
          ? 'exact-flop-turn-river-weighted-dcfr-selective-v1'
          : 'exact-flop-turn-river-weighted-dcfr-cycle-v1');
      }
      expect(snapshot.warmStart).toBeUndefined();
      if (!isShallow) {
        const { nodes, comboActionCells, geometryNodes, boardContexts, boardKernels } = source.snapshot;
        expect(snapshot).toMatchObject({ nodes, comboActionCells, geometryNodes, boardContexts, boardKernels });
      }
      const quality = snapshot.quality;
      expect(quality.requestedTargetBb).toBe((game.potBeforeStreet / game.unitsPerBb) * STANDARD);
      const gains = quality.bestResponseValueBb.map((value, seat) => Math.max(0, value - quality.profileValueBb[seat]));
      expect(quality.responseGainBb).toEqual(gains);
      expect(quality.nashConvBb).toBe(gains[0] + gains[1]);
      expect(quality.nashConvBb).toBeLessThanOrEqual(quality.requestedTargetBb);
      expect(quality.attainedPotFraction).toBe(quality.nashConvBb / quality.startingPotBb);
      expect(quality.exploitabilityBb).toBe(quality.nashConvBb / 2);

      validateView(view, game, snapshot, []);
      validateView(afterCheck, game, snapshot, ['check']);
      expect(view.actions).toEqual(root.actions);
      expect(view.state).toEqual(root.state);
      expect(afterCheck.actions).toEqual(checked.actions);
      expect(afterCheck.state).toEqual(checked.state);
      verifyPosterior(view, support.rootPosterior);
      const checkIndex = view.actions.findIndex(action => action.id === 'check');
      const checkReach = view.rows.reduce((total, row) => total + row.posteriorWeight * row.probabilities[checkIndex], 0);
      expect(Math.abs(afterCheck.reachProbability - checkReach)).toBeLessThanOrEqual(1e-10 * checkReach);
      const postCheck = new LiveRanges(game);
      postCheck.observe(view, 'check');
      verifyPosterior(afterCheck, postCheck.publicRanges()[1]);

      validateRuntime(runtime);
      expect(runtime.computeThreads).toBeGreaterThan(1);
      expect(runtime.phases).toBeDefined();
      const { trainingMs, qualificationMs } = runtime.phases!;
      expect(trainingMs).toBeGreaterThan(0);
      expect(qualificationMs).toBeGreaterThan(0);
      const activeMs = Object.values(runtime.phases!).reduce((total, ms) => total + ms, 0);
      expect(activeMs).toBeLessThanOrEqual(runtime.elapsedMs + 0.1);
      expect(runtime.elapsedMs).toBeLessThanOrEqual(row.solveMs + 0.1);
      for (const value of [row.solveMs, row.navigationMs]) {
        expect(Number.isFinite(value) && value > 0).toBe(true);
      }
      expect(runtime.allocatorPeakBytes).toBeGreaterThan(0);
      expect(runtime.wasmMemoryBytes).toBeGreaterThanOrEqual(runtime.allocatorPeakBytes);
      expect(runtime.wasmMemoryBytes).toBeLessThanOrEqual(options.memoryBudgetBytes);
    }
    expect(new Set(trials.map(row => row.snapshot.strategyKey)).size).toBe(1);
  });

  it('reproduces both narrow strategies across three back-to-back runs', () => {
    const first = readReceipt<typeof receipt>('expanded-speed-narrow-2026-12-31');
    const repeated = readReceipt<typeof receipt>('expanded-speed-repeated-2026-12-31');
    expect(repeated).toMatchObject({
      schema: first.schema, solverUrl: first.solverUrl, fixtures: first.fixtures,
      repeats: 3, pending: false, crossOriginIsolated: true,
    });
    expect(repeated.error).toBeUndefined();
    expect(repeated.rows).toHaveLength(6);
    for (const { caseId, snapshot, view, afterCheck, options } of first.rows) {
      const trials = repeated.rows.filter(row => row.caseId === caseId);
      expect(trials.map(row => row.trial)).toEqual([1, 2, 3]);
      for (const row of trials) {
        expect(row.error).toBeUndefined();
        expect(row.visible).toBe(true);
        expect(row.options).toEqual(options);
        expect(row.snapshot).toEqual(snapshot);
        expect(row.view).toEqual(view);
        expect(row.afterCheck).toEqual(afterCheck);
        validateRuntime(row.runtime);
        expect(row.runtime.computeThreads).toBeGreaterThan(1);
        expect(row.solveMs).toBeGreaterThan(0);
      }
    }
  });

  it.each([
    ['expanded-speed-pair-2026-12-31', [
      ['100-single', 'wide-flop-cycle'],
      ['200-single', 'wide-flop-selective'],
      ['200-single-lag', 'wide-flop-selective'],
    ]],
    ['expanded-speed-short-2026-12-31', [
      ['25-single-100', 'wide-flop-cycle'],
      ['25-single-200', 'wide-flop-cycle'],
    ]],
    ['expanded-speed-narrow-2026-12-31', [
      ['100-fourBet', 'wide-flop-cycle'],
      ['200-fiveBet', 'wide-flop-cycle'],
    ]],
  ] as const)('reproduces the strategies selected by the production worker in %s', (file, cases) => {
    const followup = readReceipt<typeof receipt>(file);
    expect(followup).toMatchObject({
      schema: receipt.schema, sourceReceipt: receipt.sourceReceipt, pending: false, crossOriginIsolated: true, repeats: 1,
    });
    expect(followup.error).toBeUndefined();
    expect(followup.rows.map(row => row.caseId)).toEqual(cases.map(([caseId]) => caseId));
    expect(followup.fixtures).toEqual(cases.map(([caseId]) => receipt.fixtures.find(fixture => fixture.caseId === caseId)));

    for (const [index, [caseId, expectedSchedule]] of cases.entries()) {
      const fixture = followup.fixtures[index];
      const row = followup.rows[index];
      expect(row.error).toBeUndefined();
      expect(row.trial).toBe(1);
      expect(row.visible).toBe(true);
      const source = archived.rows.find(candidate => candidate.snapshot.gameKey === fixture.sourceGameKey);
      if (!source) throw new Error(`No archived measurement for ${caseId}`);
      const game = caseId.startsWith('25-') ? shallowGame(source.game) : source.game;
      const { options, runtime, snapshot, view, afterCheck } = row;
      expect(options).toEqual(source.options);
      validateRuntime(runtime);
      // The historical worker selected this schedule. Preflight it explicitly so
      // later default changes cannot reinterpret a saved result.
      const lanes = runtime.computeThreads;
      if (lanes === undefined || lanes === 1) throw new Error(`Missing threaded lanes for ${caseId}`);
      const plan = decodeSolverPlan(
        wasm.postflop_solver_plan(JSON.stringify({ game, options, trainingSchedule: expectedSchedule }), lanes), lanes,
      );
      const algorithm = `exact-flop-turn-river-weighted-dcfr-${expectedSchedule.slice('wide-flop-'.length)}-v1`;
      expect(plan).toMatchObject({ fits: true, gameKey: fixture.expectedGameKey });
      expect(plan.workerThreads).toBeGreaterThan(1);
      expect(runtime.computeThreads).toBe(plan.workerThreads);
      expect(snapshot).toMatchObject({ algorithm, gameKey: plan.gameKey, estimatedPeakBytes: plan.estimatedPeakBytes });
      validateSnapshot(snapshot, game, options, true);
      for (const value of [row.solveMs, row.navigationMs, runtime.elapsedMs]) {
        expect(Number.isFinite(value) && value > 0).toBe(true);
      }

      const prior = [
        ...receipt.rows.filter(candidate => candidate.caseId === caseId),
        ...shallowControl.rows.filter(candidate => candidate.caseId === caseId),
        { snapshot: source.snapshot, view: source.view, afterCheck: source.actionViews.find(v => v.path.join('/') === 'check') },
      ].find(candidate => candidate.snapshot.algorithm === algorithm && candidate.snapshot.gameKey === plan.gameKey);
      if (!prior) throw new Error(`No prior ${algorithm} measurement for ${caseId}`);
      if (caseId === '200-fiveBet') {
        // The new checkpoint can qualify a different frozen strategy.
        expect(snapshot.iterations).toBeGreaterThanOrEqual(104);
        expect(snapshot.iterations).toBeLessThan(prior.snapshot.iterations);
        expect(snapshot.strategyKey).not.toBe(prior.snapshot.strategyKey);
        validateView(view, game, snapshot, []);
        validateView(afterCheck, game, snapshot, ['check']);
        verifyPosterior(view, prior.view.rows.map(({ comboKey, posteriorWeight: weight }) => ({ comboKey, weight })));
        const postCheck = new LiveRanges(game);
        postCheck.observe(view, 'check');
        verifyPosterior(afterCheck, postCheck.publicRanges()[1]);
        continue;
      }
      expect(snapshot).toEqual(prior.snapshot);
      expect(view).toEqual(prior.view);
      expect(afterCheck).toEqual(prior.afterCheck);
    }
  });
});
