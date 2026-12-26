import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { test } from 'node:test';

const load = name => JSON.parse(readFileSync(
  new URL(`../../data/postflop/dcfr-${name}.json`, import.meta.url),
));
const previous = load('training-cost-2026-12-23');
const report = load('five-outcomes-2026-12-25');

test('the five-outcome pass retains the archived strategies and both full best responses', () => {
  assert.equal(report.threadedWasmSha256.baseline, previous.threadedWasmSha256.production);
  assert.notEqual(report.threadedWasmSha256.current, report.threadedWasmSha256.baseline);
  for (const width of [128, 256]) {
    const { snapshot, runs, memoryBudgetBytes } = report.production[width];
    const archived = previous.production[width].baseline;
    assert.deepEqual(snapshot, archived.snapshot);
    assert.equal(memoryBudgetBytes, archived.memoryBudgetBytes);
    const q = snapshot.quality;
    assert.equal(q.requestedPotFraction, 0.005);
    assert.equal(q.nashConvBb, q.responseGainBb[0] + q.responseGainBb[1]);
    assert.ok(q.qualified && q.nashConvBb <= 0.005 * q.startingPotBb);
    assert.deepEqual(report.nativeNashConvBbByIteration[width].at(-1),
      [snapshot.iterations, q.nashConvBb]);
    for (const version of ['baseline', 'current']) {
      const trials = runs.filter(t => t.version === version);
      assert.equal(trials.length, width === 128 ? 4 : 2);
      for (const t of trials) {
        assert.equal(t.id, archived.runs[0].id);
        assert.equal(t.status, 'qualified');
        assert.ok(t.foregroundThroughout);
        assert.equal(t.runtime.computeThreads, 10);
        assert.ok(t.runtime.phases.trainingMs > 0 && t.runtime.phases.qualificationMs > 0);
        assert.ok(t.runtime.allocatorPeakBytes <= snapshot.estimatedPeakBytes);
        assert.equal(t.navMs.length, 2);
      }
    }
  }
  for (const key of ['strategyKey', 'gameKey']) {
    assert.equal(report.form[key], report.production[128].snapshot[key]);
  }
});

test('paired measurements include every update and independently qualified snapshots', () => {
  assert.deepEqual(report.pairedTraining[128].map(t => t.candidateFirst), [false, true]);
  for (const width of [128, 256]) {
    const { snapshot } = report.production[width];
    for (const r of report.pairedTraining[width]) {
      assert.deepEqual(r.snapshot, snapshot);
      assert.equal(r.iterations, snapshot.iterations);
      assert.equal(r.blocksMs.length, Math.ceil(snapshot.iterations / 8));
      for (const [i, key] of ['baseline', 'candidate'].entries()) {
        assert.equal(r.totalMs[key], r.blocksMs.reduce((sum, row) => sum + row[i], 0));
      }
    }
  }
});

test('the 128-hand follow-ups keep the worker settings and require the same qualification', () => {
  assert.deepEqual(report.spaced128.map(t => t.version), ['current', 'baseline']);
  assert.deepEqual(report.initial128.map(t => t.version), ['baseline', 'baseline']);
  for (const t of [...report.initial128, ...report.spaced128]) {
    assert.equal(t.status, 'qualified');
    assert.equal(t.id, report.production[128].runs[0].id);
    assert.equal(t.runtime.computeThreads, 10);
    assert.ok(t.foregroundThroughout && t.elapsedMs >= t.runtime.phases.trainingMs);
  }
  // Faster fixed-work diagnostics cannot relax the stopping threshold.
  const { fixedPoint, alternatingRivers } = report.experiments;
  const limit = report.production[128].snapshot.quality.requestedTargetBb;
  assert.ok(!fixedPoint.qualified && fixedPoint.nashConvBb > limit);
  for (const { checkpoints } of alternatingRivers) {
    assert.ok(checkpoints.every(c => c.nashConvBb > limit));
  }
});
