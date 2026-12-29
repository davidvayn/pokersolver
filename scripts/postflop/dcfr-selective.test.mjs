import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { test } from 'node:test';

const read = file => JSON.parse(readFileSync(
  new URL(`../../data/postflop/${file}`, import.meta.url),
));
const report = read('dcfr-selective-2026-12-29.json');
const prior = read('dcfr-adaptive-2026-12-28.json');
const { control, production, verification, experiments } = report;
const widths = [512, 768, 1176];

test('the control replays the previous production games and strategies', () => {
  assert.equal(report.controlWasmSha256, prior.threadedWasmSha256);
  assert.notEqual(report.threadedWasmSha256, report.controlWasmSha256);
  for (const run of [control, production]) {
    assert.ok(run.complete && run.crossOriginIsolated && run.navigation);
    assert.deepEqual(run.options, prior.production.options);
    assert.equal(run.results.length, widths.length);
    for (const [i, r] of run.results.entries()) {
      assert.equal(r.id, `flop-scale-high-r${widths[i]}-d100`);
      assert.equal(r.status, 'qualified');
      assert.ok(r.foregroundThroughout);
      assert.equal(r.runtime.computeThreads, 10);
      assert.equal(r.navMs.length, 2);
      assert.ok(r.navMs.every(t => t >= 0));
      const { preparationMs, trainingMs, qualificationMs } = r.runtime.phases;
      assert.ok(preparationMs > 0 && trainingMs > 0 && qualificationMs > 0);
      assert.ok(r.elapsedMs >= preparationMs + trainingMs + qualificationMs);
    }
  }
  assert.deepEqual(control.results.map(r => r.snapshot), prior.production.results.map(r => r.snapshot));
});

test('selective river averaging qualifies the same games with both exact gains', () => {
  for (const [i, width] of widths.entries()) {
    const { snapshot: s, runtime } = production.results[i];
    const old = control.results[i].snapshot;
    const { nativeSnapshotMatched, nativeNashConvBbByIteration: checks, preflight } = verification[width];
    assert.ok(nativeSnapshotMatched);
    assert.equal(s.algorithm, 'exact-flop-turn-river-weighted-dcfr-selective-v1');
    assert.notEqual(s.strategyKey, old.strategyKey);
    for (const key of ['gameKey', 'nodes', 'boardContexts', 'boardKernels', 'geometryNodes',
      'layout', 'comboActionCells', 'estimatedPeakBytes']) assert.equal(s[key], old[key]);
    assert.equal(preflight.maximumPrivateRows, width);
    assert.equal(preflight.gameKey, s.gameKey);
    assert.equal(preflight.estimatedPeakBytes, s.estimatedPeakBytes);
    assert.ok(preflight.fits && s.estimatedPeakBytes <= production.options.memoryBudgetBytes);
    assert.ok(runtime.allocatorPeakBytes <= s.estimatedPeakBytes);
    assert.ok(runtime.wasmMemoryBytes <= production.options.memoryBudgetBytes);
    const q = s.quality;
    assert.equal(q.requestedPotFraction, 0.005);
    assert.equal(q.requestedTargetBb, 0.01);
    assert.equal(q.nashConvBb, q.responseGainBb[0] + q.responseGainBb[1]);
    for (const p of [0, 1]) {
      assert.equal(q.responseGainBb[p], Math.max(0, q.bestResponseValueBb[p] - q.profileValueBb[p]));
    }
    assert.ok(q.qualified && q.nashConvBb <= q.requestedTargetBb);
    assert.deepEqual(checks.at(-1), [s.iterations, q.nashConvBb]);
    assert.ok(checks.slice(0, -1).every(([, gap]) => gap > q.requestedTargetBb));
    assert.ok(checks.every(([t], j) => j === 0 || t > checks[j - 1][0]));
  }
  const full = production.results.at(-1).snapshot;
  assert.equal(report.developmentForm.gameKey, full.gameKey);
  assert.equal(report.developmentForm.strategyKey, full.strategyKey);
});

test('the new payoff path preserves the earlier 512-hand adaptive check', () => {
  const rows = experiments.payoffs512;
  const old = rows.find(r => r.build === 'previous');
  const replay = rows.find(r => r.build === 'new' && r.schedule === 'wide-flop-adaptive');
  assert.deepEqual(old.quality, replay.quality);
  for (const row of rows) {
    assert.equal(row.gameKey, production.results[0].snapshot.gameKey);
    assert.equal(row.iterations, 44);
    assert.equal(row.quality.qualified, false);
  }
  const sampled = rows.filter(r => r.schedule === 'wide-flop-selective');
  assert.equal(sampled.length, 2);
  assert.deepEqual(sampled[0].quality, sampled[1].quality);
  assert.deepEqual([44, sampled[0].quality.nashConvBb], verification[512].nativeNashConvBbByIteration[1]);
});

test('the rejected river shortcuts missed at comparable work or identical starts', () => {
  const { sampling64, skippedRegrets64 } = experiments;
  const full = sampling64.baseline.quality.find(([n]) => n === 48);
  for (const mode of ['half-checkdown', 'half-plain']) {
    const sampled = sampling64[mode].quality.find(([n]) => n === 96);
    assert.ok(sampled[1] > full[1]);
  }
  const { baseline, half } = skippedRegrets64;
  assert.equal(baseline[0].iterations, 64);
  assert.deepEqual(baseline[0], half[0]);
  assert.equal(baseline.find(r => r.iterations === 128).qualified, true);
  assert.equal(half.find(r => r.iterations === 128).qualified, false);
});

test('standalone 1,176-hand runs reproduce both full-range strategies', () => {
  for (const [label, series] of [['adaptive', control], ['selective', production]]) {
    const run = report.standalone[label];
    assert.ok(run.complete && run.crossOriginIsolated);
    assert.deepEqual(run.options, series.options);
    assert.equal(run.results.length, 1);
    const [r] = run.results;
    assert.equal(r.status, 'qualified');
    assert.ok(r.elapsedMs > 0 && r.foregroundThroughout);
    assert.equal(r.runtime.computeThreads, 10);
    assert.deepEqual(r.snapshot, series.results.at(-1).snapshot);
  }
});
