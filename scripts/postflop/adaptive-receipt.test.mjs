import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import { readFileSync } from 'node:fs';
import { test } from 'node:test';
import { fileURLToPath } from 'node:url';
import { gunzipSync } from 'node:zlib';

const receipt = name => JSON.parse(gunzipSync(readFileSync(
  new URL(`../../data/postflop/${name}-2026-12-30.json.gz`, import.meta.url))));
const report = receipt('adaptive-refinement');
const control = receipt('wide-refinement');
const historical = JSON.parse(readFileSync(new URL('../../data/postflop/dcfr-wide-2026-12-19.json', import.meta.url)));
const widths = [64, 128];
const ids = widths.map(width => `flop-100bb-${width}`);
const strength = 0.18;
const target = 0.005;
const budget = 2_000_000_000;
const warmAlgorithm = 'exact-flop-turn-river-dcfr-warm-f32x4-f64-v1';
const trainingSchedule = 'wide-flop-seeded';
const additions = [0, 1].map(actor => ({ actor, kind: 'bet', basisPoints: 15_000 }));
const trials = id => report.results.filter(row => row.id === id);

function checkQualification({ quality, estimatedPeakBytes, iterations }) {
  assert.ok(Number.isSafeInteger(iterations) && iterations > 0);
  assert.equal(quality.qualified, true);
  assert.equal(quality.startingPotBb, 2);
  assert.equal(quality.requestedPotFraction, target);
  assert.equal(quality.requestedTargetBb, 2 * target);
  assert.ok(quality.nashConvBb >= 0 && quality.nashConvBb <= quality.requestedTargetBb);
  assert.ok(Number.isSafeInteger(estimatedPeakBytes) && estimatedPeakBytes > 0 && estimatedPeakBytes <= budget);
}

function checkMeasurements({ baseline, audit, apply, endToEndMs, memory, navigation }) {
  const stages = [baseline, audit, apply];
  for (const { status, elapsedMs, runtime } of stages) {
    assert.equal(status, 'delivered');
    assert.ok(Number.isFinite(elapsedMs) && elapsedMs > 0);
    assert.ok(Number.isFinite(runtime.elapsedMs) && runtime.elapsedMs >= 0);
    assert.ok(Number.isSafeInteger(runtime.allocatorPeakBytes) && runtime.allocatorPeakBytes > 0);
    assert.ok(Number.isSafeInteger(runtime.wasmMemoryBytes) && runtime.wasmMemoryBytes > 0);
  }
  const phases = ['preparationMs', 'trainingMs', 'qualificationMs', 'comparisonMs']
    .map(phase => audit.runtime.auditPhases[phase]);
  assert.ok(phases.every(ms => Number.isFinite(ms) && ms > 0));
  assert.ok(phases.reduce((sum, ms) => sum + ms, 0) <= audit.runtime.elapsedMs);
  assert.ok(Number.isFinite(endToEndMs) && endToEndMs >= stages.reduce((sum, stage) => sum + stage.elapsedMs, 0));
  assert.equal(memory.measuredThrough, 'activation');
  assert.equal(memory.projectedCombinedPeakBytes, audit.combinedEstimatedPeakBytes);
  assert.ok(Number.isSafeInteger(memory.projectedCombinedPeakBytes) &&
    memory.projectedCombinedPeakBytes >= audit.reference.estimatedPeakBytes && memory.projectedCombinedPeakBytes <= budget);
  assert.equal(memory.allocatorPeakBytes, Math.max(...stages.map(stage => stage.runtime.allocatorPeakBytes)));
  assert.equal(memory.wasmMemoryBytes, Math.max(...stages.map(stage => stage.runtime.wasmMemoryBytes)));
  assert.ok(memory.allocatorPeakBytes <= budget);
  assert.deepEqual(navigation.map(nav => nav.label),
    ['first-check', 'repeat-check', 'check-check', 'first-next-street', 'repeat-next-street']);
  for (const nav of navigation) {
    assert.equal(nav.status, 'verified');
    assert.ok(Number.isFinite(nav.elapsedMs) && nav.elapsedMs >= 0);
    assert.equal(nav.view.gameKey, apply.snapshot.gameKey);
    assert.equal(nav.view.strategyKey, apply.snapshot.strategyKey);
    assert.deepEqual(nav.view.path, nav.path);
  }
}

test('adaptive wide-flop trials qualify and activate the warmed reference within budget', () => {
  assert.equal(report.schema, 'postflop-refinement-browser-worker-v1');
  assert.equal(report.adaptive, true);
  assert.equal(report.complete, true);
  assert.equal(report.crossOriginIsolated, true);
  assert.deepEqual(report.options, { targetPotFraction: target, memoryBudgetBytes: budget });
  assert.equal(report.repeats, 3);
  assert.deepEqual(report.fixtures.map(({ id }) => id).sort(), ids.toSorted());
  assert.equal(report.results.length, widths.length * report.repeats);

  for (const [index, id] of ids.entries()) {
    const { game } = report.fixtures.find(fixture => fixture.id === id);
    assert.deepEqual(game, historical.fixtures[widths[index]]);
    const cold = control.results.find(row => row.id === id);
    const rows = trials(id);
    assert.deepEqual(rows.map(row => row.trial), [0, 1, 2]);
    for (const row of rows) {
      const { baseline: { snapshot: base }, audit: { adaptive, reference, score, retainedPolicy }, apply, quality } = row;
      assert.equal(row.status, 'measured');
      assert.equal(row.foregroundThroughout, true);
      assert.equal(base.gameKey, cold.baseline.snapshot.gameKey);
      assert.equal(base.strategyKey, cold.baseline.snapshot.strategyKey);
      assert.equal(reference.gameKey, cold.audit.reference.gameKey);
      assert.equal(reference.algorithm, warmAlgorithm);
      assert.deepEqual(reference.warmStart, [base.strategyKey, strength]);
      assert.match(reference.strategyKey, /^[a-f0-9]{64}$/);
      assert.notEqual(reference.strategyKey, cold.audit.reference.strategyKey);
      assert.deepEqual(reference, rows[0].audit.reference);
      assert.deepEqual(score, rows[0].audit.score);
      assert.equal(adaptive.warmStart, true);
      assert.equal(adaptive.screenedCandidates, 58);
      assert.equal(adaptive.legalCandidates, 30);
      assert.deepEqual(retainedPolicy, { additions, snapshot: reference });
      assert.deepEqual(row.referenceMatch, { game: true, strategy: true });
      assert.deepEqual(apply.snapshot, reference);
      assert.equal(apply.view.gameKey, reference.gameKey);
      assert.equal(apply.view.strategyKey, reference.strategyKey);
      assert.deepEqual(apply.view.path, []);

      checkQualification(base);
      checkQualification(reference);
      assert.equal(score.baseGameKey, base.gameKey);
      assert.equal(score.baseStrategyKey, base.strategyKey);
      assert.equal(score.expandedGameKey, reference.gameKey);
      assert.equal(score.expandedStrategyKey, reference.strategyKey);
      assert.equal(score.startingPotBb, base.quality.startingPotBb);
      assert.deepEqual(score.profileValueBb, base.quality.profileValueBb);
      assert.deepEqual(score.restrictedBestResponseValueBb, base.quality.bestResponseValueBb);
      assert.equal(score.restrictedNashConvBb, base.quality.nashConvBb);
      assert.ok(Math.abs(score.restrictedNashConvBb + score.addedResponseGainBb[0] + score.addedResponseGainBb[1] -
        score.expandedNashConvBb) < 1e-10);
      const refined = reference.quality.nashConvBb;
      assert.equal(quality.originalExpandedNashConvBb, score.expandedNashConvBb);
      assert.equal(quality.refinedNashConvBb, refined);
      assert.equal(quality.refinedExpandedNashConvBb, refined);
      assert.equal(quality.referenceTargetMet, true);
      assert.equal(quality.improvementBb, score.expandedNashConvBb - refined);
      assert.ok(quality.improvementBb > 0);
      checkMeasurements(row);
    }
  }
});

test('the browser UI and budget refusal preserve the expected strategy identities', () => {
  const { budgetControl, uiKeys } = report;
  const { baseline, apply } = trials(ids[0])[0];
  assert.deepEqual(uiKeys, [baseline.snapshot.strategyKey, apply.snapshot.strategyKey]);
  assert.deepEqual(budgetControl.options, { memoryBudgetBytes: 800_000_000, targetPotFraction: target });
  assert.equal(budgetControl.gameKey, baseline.snapshot.gameKey);
  assert.equal(budgetControl.strategyKey, baseline.snapshot.strategyKey);
  assert.equal(budgetControl.decline, 'audit-unverified');
  assert.match(budgetControl.reason, /memory-budget/);
  assert.equal(budgetControl.navigation, 'view');
  assert.equal(budgetControl.preserved, true);
  const { coldFallback } = report;
  const cold = control.results.find(row => row.id === ids[0]);
  assert.equal(coldFallback.options.memoryBudgetBytes, 2 ** 30);
  assert.equal(coldFallback.adaptive.warmStart, false);
  assert.equal(coldFallback.strategyKey, baseline.snapshot.strategyKey);
  assert.equal(coldFallback.expanded.strategyKey, cold.audit.reference.strategyKey);
  assert.deepEqual(coldFallback.expanded.quality, cold.audit.reference.quality);
  assert.ok(coldFallback.projected <= 2 ** 30);
  assert.equal(coldFallback.preserved, true);
});

test('the four-hand cold control expands a different menu with first raises', () => {
  const { game, adaptive, original, expanded, offer, score, preserved } = report.raiseControl;
  assert.deepEqual(game.ranges, historical.fixtures[64].ranges.map(range => range.slice(0, 4)));
  assert.equal(game.betting.maxRaises, 1);
  assert.deepEqual(adaptive, { screenedCandidates: 116, legalCandidates: 88, warmStart: false });
  assert.deepEqual(offer, [
    ...[0, 1].map(actor => ({ actor, kind: 'bet', basisPoints: 2500 })),
    ...[0, 1].map(actor => ({ actor, kind: 'raise', basisPoints: 5000 })),
  ]);
  assert.equal(preserved, true);
  assert.equal(original.quality.qualified, true);
  assert.equal(expanded.quality.qualified, true);
  assert.equal(expanded.quality.startingPotBb, 20);
  assert.equal(score.baseStrategyKey, original.strategyKey);
  assert.equal(score.expandedStrategyKey, expanded.strategyKey);
  assert.ok(expanded.quality.nashConvBb < score.expandedNashConvBb);
  assert.ok(expanded.quality.nashConvBb <= 20 * target);
});

test('native release reproduces the two warmed browser strategies', {
  skip: process.env.POSTFLOP_ADAPTIVE_REPLAY !== '1',
}, () => {
  const binary = fileURLToPath(new URL('../../postflop-core/target/release/river', import.meta.url));
  for (const id of ids) {
    const { game } = report.fixtures.find(fixture => fixture.id === id);
    const { baseline: { snapshot: base }, audit: { reference, runtime } } = trials(id)[0];
    const expanded = structuredClone(game);
    for (const { actor, basisPoints } of additions) expanded.betting.streets[0].bets[actor].push({ kind: 'pot', basisPoints });
    const replay = JSON.parse(execFileSync(binary, [], {
      encoding: 'utf8',
      input: JSON.stringify({
        game: expanded, options: report.options, trainingSchedule, iterations: reference.iterations,
        warmStartFrom: { game, iterations: base.iterations, trainingSchedule, strength, strategyKey: base.strategyKey },
      }),
      env: { ...process.env, RAYON_NUM_THREADS: String(runtime.computeThreads - 1) },
      timeout: 120_000,
    }));
    assert.equal(replay.ok, true, JSON.stringify(replay.error));
    const { snapshot } = replay.result;
    for (const field of ['algorithm', 'gameKey', 'strategyKey', 'iterations', 'warmStart', 'quality']) {
      assert.deepEqual(snapshot[field], reference[field], `${id} ${field}`);
    }
  }
});
