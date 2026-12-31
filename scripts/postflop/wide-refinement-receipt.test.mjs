import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import { readFileSync } from 'node:fs';
import { test } from 'node:test';
import { fileURLToPath } from 'node:url';
import { gunzipSync } from 'node:zlib';

const receipt = new URL('../../data/postflop/wide-refinement-2026-12-30.json.gz', import.meta.url);
const report = JSON.parse(gunzipSync(readFileSync(receipt)));
const historical = JSON.parse(readFileSync(
  new URL('../../data/postflop/dcfr-wide-2026-12-19.json', import.meta.url)));
const target = 0.005;
const algorithm = 'exact-flop-turn-river-weighted-dcfr-seeded-f32x4-f64-v1';
const key = /^[a-f0-9]{64}$/;
const addedOpeningSizes = [
  { actor: 0, kind: 'bet', basisPoints: 15_000 },
  { actor: 1, kind: 'bet', basisPoints: 15_000 },
];
const widths = [64, 128];
const trials = width => report.results.filter(row => row.id === `flop-100bb-${width}`);
const close = (a, b) => assert.ok(Math.abs(a - b) < 1e-10, `${a} differs from ${b}`);

function checkQualified(snapshot, startingPotBb) {
  assert.match(snapshot.gameKey, key);
  assert.match(snapshot.strategyKey, key);
  assert.equal(snapshot.algorithm, algorithm);
  assert.ok(Number.isSafeInteger(snapshot.iterations) && snapshot.iterations > 0);
  assert.ok(Number.isSafeInteger(snapshot.estimatedPeakBytes) &&
    snapshot.estimatedPeakBytes > 0 && snapshot.estimatedPeakBytes <= report.options.memoryBudgetBytes);
  const { quality } = snapshot;
  assert.equal(quality.qualified, true);
  assert.equal(quality.startingPotBb, startingPotBb);
  assert.equal(quality.requestedPotFraction, target);
  assert.equal(quality.requestedTargetBb, startingPotBb * target);
  assert.ok(quality.nashConvBb >= 0 && quality.nashConvBb <= quality.requestedTargetBb);
  close(quality.attainedPotFraction, quality.nashConvBb / startingPotBb);
  close(quality.exploitabilityBb * 2, quality.nashConvBb);
}

function checkScore(score, base, reference) {
  assert.equal(score.baseGameKey, base.gameKey);
  assert.equal(score.baseStrategyKey, base.strategyKey);
  assert.equal(score.expandedGameKey, reference.gameKey);
  assert.equal(score.expandedStrategyKey, reference.strategyKey);
  assert.equal(score.startingPotBb, base.quality.startingPotBb);
  assert.deepEqual(score.profileValueBb, base.quality.profileValueBb);
  assert.deepEqual(score.restrictedBestResponseValueBb, base.quality.bestResponseValueBb);
  assert.equal(score.restrictedNashConvBb, base.quality.nashConvBb);
  close(score.expandedNashConvBb, score.restrictedNashConvBb + score.addedResponseGainBb[0] + score.addedResponseGainBb[1]);
  close(score.expandedNashConvBb, score.responseGainBb[0] + score.responseGainBb[1]);
  close(score.expandedNashConvBb, score.expandedExploitabilityBb * 2);
  assert.deepEqual(score.candidates.toSorted((a, b) => a.actor - b.actor).map(candidate => ({
    actor: candidate.actor, path: candidate.path, actionId: candidate.actionId, wagerTargetChips: candidate.wagerTargetChips,
  })), [
    { actor: 0, path: [], actionId: 'wager:3000', wagerTargetChips: 3000 },
    { actor: 1, path: ['check'], actionId: 'wager:3000', wagerTargetChips: 3000 },
  ]);
  for (const candidate of score.candidates) {
    const tolerance = 1e-9 * (1 + score.startingPotBb + 200);
    assert.ok(candidate.gainBb >= 0 && candidate.gainBb <= score.addedResponseGainBb[candidate.actor] + tolerance);
  }
}

function checkView(view, snapshot, path, board) {
  assert.equal(view.gameKey, snapshot.gameKey);
  assert.equal(view.strategyKey, snapshot.strategyKey);
  assert.deepEqual(view.path, path);
  assert.deepEqual(view.state.board, board);
}

function checkDecision(view, actor, rows, actionIds) {
  assert.equal(view.state.phase, 'decision');
  assert.equal(view.state.toAct, actor);
  assert.equal(view.rows, rows);
  assert.equal(view.chanceCards, 0);
  assert.deepEqual(view.actions.map(action => action.id), actionIds);
}

function legalRows(range, board) {
  return range.filter(({ comboKey, weight }) => {
    const high = Math.floor((1 + Math.sqrt(1 + 8 * comboKey)) / 2);
    const low = comboKey - high * (high - 1) / 2;
    return weight > 0 && !board.includes(high) && !board.includes(low);
  }).length;
}

function checkNavigation(row, game, width) {
  const board = game.board.toSorted((a, b) => a - b);
  const originalActions = ['check', 'wager:1000', 'wager:100000'];
  const expandedActions = ['check', 'wager:1000', 'wager:3000', 'wager:100000'];
  const { baseline, apply, navigation } = row;
  checkView(baseline.view, baseline.snapshot, [], board);
  checkDecision(baseline.view, 0, width, originalActions);
  checkView(apply.view, apply.snapshot, [], board);
  checkDecision(apply.view, 0, width, expandedActions);

  assert.deepEqual(navigation.map(nav => nav.label),
    ['first-check', 'repeat-check', 'check-check', 'first-next-street', 'repeat-next-street']);
  assert.ok(navigation.every(nav => nav.status === 'verified' && Number.isFinite(nav.elapsedMs) && nav.elapsedMs >= 0));
  const [first, repeated, closed, turn, turnAgain] = navigation;
  for (const nav of [first, repeated]) {
    assert.deepEqual(nav.path, ['check']);
    checkView(nav.view, apply.snapshot, nav.path, board);
    checkDecision(nav.view, 1, width, expandedActions);
  }
  assert.deepEqual(repeated.view, first.view);
  assert.deepEqual(closed.path, ['check', 'check']);
  checkView(closed.view, apply.snapshot, closed.path, board);
  assert.equal(closed.view.state.phase, 'chance');
  assert.equal(closed.view.state.toAct, null);
  assert.deepEqual(closed.view.actions, []);
  assert.equal(closed.view.rows, 0);
  assert.equal(closed.view.chanceCards, 49);

  assert.match(turn.path[2], /^card:(?:[0-9]|[1-4][0-9]|5[01])$/);
  assert.equal(turn.path.length, 3);
  assert.deepEqual(turn.path.slice(0, 2), closed.path);
  const card = Number(turn.path[2].slice(5));
  assert.ok(!board.includes(card));
  const turnBoard = [...board, card];
  assert.deepEqual(turnAgain.path, turn.path);
  checkView(turn.view, apply.snapshot, turn.path, turnBoard);
  checkDecision(turn.view, 0, legalRows(game.ranges[0], turnBoard), originalActions);
  assert.deepEqual(turnAgain.view, turn.view);
}

function checkMemory(row) {
  const { baseline, audit, apply } = row;
  const { preparationMs, trainingMs, qualificationMs, comparisonMs } = audit.runtime.auditPhases;
  const phases = [preparationMs, trainingMs, qualificationMs, comparisonMs];
  assert.ok(phases.every(ms => Number.isFinite(ms) && ms > 0));
  assert.ok(phases.reduce((sum, ms) => sum + ms, 0) <= audit.runtime.elapsedMs);
  const runtimes = [baseline.runtime, audit.runtime, apply.runtime];
  for (const runtime of runtimes) {
    assert.ok(Number.isFinite(runtime.elapsedMs) && runtime.elapsedMs >= 0);
    assert.ok(Number.isSafeInteger(runtime.allocatorPeakBytes) && runtime.allocatorPeakBytes > 0);
    assert.ok(Number.isSafeInteger(runtime.wasmMemoryBytes) && runtime.wasmMemoryBytes > 0);
    assert.equal(runtime.computeThreads, 10);
  }
  assert.deepEqual(row.memory, {
    measuredThrough: 'activation',
    projectedCombinedPeakBytes: audit.combinedEstimatedPeakBytes,
    baselineEstimatedPeakBytes: baseline.snapshot.estimatedPeakBytes,
    referenceEstimatedPeakBytes: audit.reference.estimatedPeakBytes,
    refinedEstimatedPeakBytes: apply.snapshot.estimatedPeakBytes,
    allocatorPeakBytes: Math.max(...runtimes.map(runtime => runtime.allocatorPeakBytes)),
    wasmMemoryBytes: Math.max(...runtimes.map(runtime => runtime.wasmMemoryBytes)),
  });
  assert.ok(Number.isSafeInteger(row.memory.projectedCombinedPeakBytes));
  assert.ok(row.memory.projectedCombinedPeakBytes >= audit.reference.estimatedPeakBytes);
  assert.ok(row.memory.projectedCombinedPeakBytes <= report.options.memoryBudgetBytes);
  assert.ok(row.memory.allocatorPeakBytes <= report.options.memoryBudgetBytes);
}

test('the wide flop receipt activates both exact qualified references in foreground trials', () => {
  assert.equal(report.schema, 'postflop-refinement-browser-worker-v1');
  assert.deepEqual(report.options, { targetPotFraction: target, memoryBudgetBytes: 2_000_000_000 });
  assert.equal(report.complete, true);
  assert.equal(report.crossOriginIsolated, true);
  assert.equal(report.active, null);
  assert.equal(report.pending, null);
  assert.ok(Number.isSafeInteger(report.repeats) && report.repeats >= 3);
  assert.equal(report.results.length, widths.length * report.repeats);
  assert.deepEqual(report.fixtures.map(fixture => fixture.id).sort(), widths.map(width => `flop-100bb-${width}`).sort());

  for (const width of widths) {
    const id = `flop-100bb-${width}`;
    const { game } = report.fixtures.find(fixture => fixture.id === id);
    assert.deepEqual(game, historical.fixtures[width]);
    assert.deepEqual(game.ranges.map(range => range.length), [width, width]);
    const rows = trials(width);
    assert.deepEqual(rows.map(row => row.trial), Array.from({ length: report.repeats }, (_, i) => i));
    for (const row of rows) {
      const { baseline, audit, apply, quality } = row;
      const { reference, retainedPolicy, score } = audit;
      const base = baseline.snapshot;
      assert.equal(row.status, 'measured');
      assert.equal(row.foregroundThroughout, true);
      assert.deepEqual(row.referenceMatch, { game: true, strategy: true });
      assert.equal(base.gameKey, historical.flops[`final${width}`].snapshot.gameKey);
      assert.notEqual(reference.gameKey, base.gameKey);
      assert.notEqual(reference.strategyKey, base.strategyKey);
      assert.ok(reference.nodes > base.nodes);
      assert.deepEqual(base, rows[0].baseline.snapshot);
      assert.deepEqual(reference, rows[0].audit.reference);
      assert.deepEqual(score, rows[0].audit.score);
      assert.deepEqual(retainedPolicy, { additions: addedOpeningSizes, snapshot: reference });
      assert.deepEqual(apply.snapshot, reference);
      assert.equal(audit.riverTrials, undefined);
      checkQualified(base, 2);
      checkQualified(reference, 2);
      checkScore(score, base, reference);
      assert.equal(quality.startingPotBb, 2);
      assert.equal(quality.targetPotFraction, target);
      assert.equal(quality.originalExpandedNashConvBb, score.expandedNashConvBb);
      assert.equal(quality.refinedNashConvBb, reference.quality.nashConvBb);
      assert.equal(quality.refinedExpandedNashConvBb, reference.quality.nashConvBb);
      assert.equal(quality.referenceTargetMet, true);
      assert.equal(quality.improvementBb, score.expandedNashConvBb - reference.quality.nashConvBb);
      // The 128-hand base can already pass with the seeded reference's
      // off-menu responses. Activation must still improve the same audit.
      if (width === 64) assert.ok(score.expandedNashConvBb > reference.quality.requestedTargetBb);
      assert.ok(quality.improvementBb > 0);
      for (const stage of [baseline, audit, apply]) {
        assert.equal(stage.status, 'delivered');
        assert.ok(Number.isFinite(stage.elapsedMs) && stage.elapsedMs > 0);
      }
      assert.ok(Number.isFinite(row.endToEndMs) && row.endToEndMs >= baseline.elapsedMs + audit.elapsedMs + apply.elapsedMs);
      checkMemory(row);
      checkNavigation(row, game, width);
    }
  }
});

test('the previous worker and intermediate runs use the same base strategies', () => {
  for (const group of [report.before, report.pilot]) {
    assert.deepEqual(group.fixtures, report.fixtures);
    assert.deepEqual(group.options, report.options);
    assert.equal(group.complete, true);
    assert.equal(group.results.length, widths.length * group.repeats);
  }
  for (const row of [...report.before.results, ...report.pilot.results, report.pilot.rested64]) {
    const current = report.results.find(trial => trial.id === row.id);
    assert.equal(row.status, 'measured');
    assert.equal(row.foregroundThroughout, true);
    assert.equal(row.baseline.snapshot.gameKey, current.baseline.snapshot.gameKey);
    assert.equal(row.baseline.snapshot.strategyKey, current.baseline.snapshot.strategyKey);
    assert.equal(row.audit.reference.gameKey, current.audit.reference.gameKey);
    assert.ok(row.memory.allocatorPeakBytes <= report.options.memoryBudgetBytes);
    if (row.audit.reference.algorithm === algorithm) {
      assert.equal(row.apply.snapshot.strategyKey, current.apply.snapshot.strategyKey);
      assert.deepEqual(row.apply.snapshot.quality, current.apply.snapshot.quality);
    } else {
      assert.equal(row.id, 'flop-100bb-128');
      assert.ok(report.before.results.includes(row));
      assert.equal(row.audit.reference.algorithm, 'exact-flop-turn-river-weighted-dcfr-f64-v1');
    }
  }
});

test('the paired river measurements reproduce the activated policies', () => {
  const { kernelTrials } = report;
  assert.equal(kernelTrials.trials.length, 4);
  for (const pair of kernelTrials.trials) {
    const reference = report.results.find(row => row.apply.snapshot.gameKey === pair.keys[0]).apply.snapshot;
    assert.equal(pair.match, true);
    assert.deepEqual(pair.keys, [reference.gameKey, reference.gameKey]);
    assert.equal(pair.hash, reference.strategyKey);
    assert.equal(pair.nc, reference.quality.attainedPotFraction);
    assert.equal(pair.n, reference.iterations);
    for (const [i, variant] of [pair.first, pair.second].entries()) {
      assert.match(kernelTrials.threadedSha256[variant], key);
      assert.equal(pair.times[i].length, Math.ceil(pair.n / 8));
      assert.ok(pair.times[i].every(ms => Number.isFinite(ms) && ms > 0));
    }
  }
});

test('a refused 800 MB audit leaves the qualified base available for navigation', () => {
  const control = report.budgetControl;
  const base = trials(64)[0].baseline.snapshot;
  assert.deepEqual(control.options, { targetPotFraction: target, memoryBudgetBytes: 800_000_000 });
  assert.equal(control.gameKey, base.gameKey);
  assert.equal(control.strategyKey, base.strategyKey);
  assert.equal(control.decline, 'audit-unverified');
  assert.match(control.reason, /memory-budget/);
  assert.equal(control.navigation, 'view');
  assert.equal(control.preserved, true);
});

test('every archived 64-hand solve, audit and activation finished within ten seconds', () => {
  const samples = trials(64);
  assert.ok(samples.length >= 3);
  for (const { endToEndMs } of samples) {
    assert.ok(endToEndMs > 0 && endToEndMs < 10_000, `64-hand workflow took ${endToEndMs} ms`);
  }
});

test('native release replays the two original and two expanded wide flop strategies', {
  skip: process.env.POSTFLOP_WIDE_REFINEMENT_REPLAY !== '1',
}, () => {
  const binary = fileURLToPath(new URL('../../postflop-core/target/release/river', import.meta.url));
  for (const width of widths) {
    const original = historical.fixtures[width];
    const expanded = structuredClone(original);
    for (const grid of expanded.betting.streets[0].bets) grid.push({ kind: 'pot', basisPoints: 15_000 });
    const { baseline, audit } = trials(width)[0];
    for (const [game, expected, threads] of [
      [original, baseline.snapshot, baseline.runtime.computeThreads],
      [expanded, audit.reference, audit.runtime.computeThreads],
    ]) {
      const replay = JSON.parse(execFileSync(binary, [], {
        encoding: 'utf8',
        input: JSON.stringify({ game, options: report.options, trainingSchedule: 'wide-flop-seeded', iterations: expected.iterations }),
        env: { ...process.env, RAYON_NUM_THREADS: String(threads - 1) },
        timeout: 120_000,
      }));
      assert.equal(replay.ok, true, JSON.stringify(replay.error));
      assert.equal(replay.result.snapshot.gameKey, expected.gameKey);
      assert.equal(replay.result.snapshot.strategyKey, expected.strategyKey);
      assert.deepEqual(replay.result.snapshot.quality, expected.quality);
    }
  }
});
