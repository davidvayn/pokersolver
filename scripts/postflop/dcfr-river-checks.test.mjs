import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { test } from 'node:test';

const load = name => JSON.parse(readFileSync(
  new URL(`../../data/postflop/dcfr-${name}-2026-12-22.json`, import.meta.url),
));
const baseline = load('parallel');
const report = load('river-checks');

function checkQuality({ quality: q }) {
  assert.equal(q.requestedPotFraction, 0.005);
  assert.equal(q.requestedTargetBb, q.startingPotBb * q.requestedPotFraction);
  assert.equal(q.nashConvBb, q.responseGainBb[0] + q.responseGainBb[1]);
  assert.ok(q.qualified && q.nashConvBb <= q.requestedTargetBb);
}

function checkWorker(t, snapshot) {
  assert.equal(t.status, 'qualified');
  assert.ok(t.foregroundThroughout && t.elapsedMs > 0);
  assert.equal(t.runtime.computeThreads, 10);
  assert.ok(t.runtime.allocatorPeakBytes <= snapshot.estimatedPeakBytes);
  assert.ok(t.runtime.phases.trainingMs > 0 && t.runtime.phases.qualificationMs > 0);
  assert.equal(t.navMs.length, 2);
}

test('paired river checks retain both best responses, profile values and strategy identities', () => {
  for (const name of ['series64', 'series128', 'series256', 'mono128run', 'paired128run']) {
    const { snapshot, memoryBudgetBytes, trials } = report.groups[name];
    assert.deepEqual(snapshot, baseline.groups[name].snapshot);
    checkQuality(snapshot);
    assert.ok(snapshot.estimatedPeakBytes <= memoryBudgetBytes);
    assert.ok(trials.length);
    for (const t of trials) checkWorker(t, snapshot);
    assert.deepEqual(report.nativeNashConvBbByIteration[name].at(-1),
      [snapshot.iterations, snapshot.quality.nashConvBb]);
  }
  for (const key of ['gameKey', 'strategyKey']) {
    assert.equal(report.formToResult[key], report.groups.series128.snapshot[key]);
  }
});

test('production comparisons include both packages on the same foreground worker fixtures', () => {
  assert.equal(report.threadedWasmSha256.baseline, baseline.threadedWasmSha256);
  assert.notEqual(report.threadedWasmSha256.current, report.threadedWasmSha256.baseline);
  for (const width of [128, 256]) {
    const { trials, snapshot } = report.groups['series' + width];
    const runs = report.production[width];
    assert.deepEqual(runs.map(r => r.version).sort(), ['baseline', 'baseline', 'current', 'current']);
    for (const t of runs) {
      assert.equal(t.id, trials[0].id);
      for (const field of ['gameKey', 'strategyKey', 'iterations', 'quality']) {
        assert.deepEqual(t[field], snapshot[field]);
      }
      checkWorker(t, snapshot);
    }
  }
});

test('matched sessions train equally and check both policies on the full game', () => {
  for (const width of [128, 256]) {
    const { cfg, runs, shipped, final, rechecks, done } = report.matchedSessions[width];
    assert.ok(done);
    assert.deepEqual(final, shipped);
    assert.equal(final.gameKey, report.groups['series' + width].snapshot.gameKey);
    checkQuality(final);
    assert.equal(runs.length * 8, final.iterations);
    assert.deepEqual(runs.filter(r => 'final_bb' in r).map(r => r.from + 8), cfg.checks);
    for (const [index, r] of runs.entries()) {
      assert.equal(r.from, index * 8);
      assert.equal(r.shipped_bb, r.final_bb);
      assert.ok(r.shipped > 0 && r.final > 0);
    }
    assert.equal(runs.at(-1).final_bb, final.quality.nashConvBb);
    assert.equal(rechecks.length, 6);
    for (const t of rechecks) assert.ok(t.shipped > 0 && t.final > 0);
  }
});
