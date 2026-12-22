import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { test } from 'node:test';

const load = file => JSON.parse(readFileSync(new URL('../../data/postflop/' + file, import.meta.url)));
const report = load('dcfr-batched-2026-12-21.json');
const { groups, nativeNashConvBbByIteration: native } = report;
const baseline = load('dcfr-extended-2026-12-21.json').snapshots[128];

function verifyStandard(q) {
  assert.equal(q.requestedPotFraction, 0.005);
  assert.equal(q.requestedTargetBb, q.startingPotBb * 0.005);
  assert.equal(q.nashConvBb, q.responseGainBb[0] + q.responseGainBb[1]);
  assert.ok(q.qualified && q.nashConvBb <= q.requestedTargetBb);
}

test('batched browser workers qualify the original game and replay natively', () => {
  for (const name of ['series128', 'series64', 'paired64', 'mono64', 'paired128run', 'mono128run']) {
    const { snapshot: s } = groups[name];
    assert.equal(s.algorithm, 'exact-flop-turn-river-weighted-dcfr-batched-f32x4-f64-v1');
    verifyStandard(s.quality);
    assert.deepEqual(native[name].at(-1), [s.iterations, s.quality.nashConvBb]);
  }
  const current = groups.series128.snapshot;
  for (const key of ['gameKey', 'nodes', 'comboActionCells', 'boardContexts', 'boardKernels']) {
    assert.equal(current[key], baseline[key]);
  }
  assert.notEqual(current.strategyKey, baseline.strategyKey);
  assert.deepEqual(groups.match128.snapshot, current);
  assert.deepEqual(groups.rested128.snapshot, current);
  assert.equal(report.formToResult.strategyKey, current.strategyKey);
  assert.equal(report.formToResult.gameKey, current.gameKey);
  assert.equal(groups.budget128.status, 'refused');
  assert.deepEqual(groups.fallback.snapshot, baseline);
  assert.ok(groups.fallback.memoryBudgetBytes < current.estimatedPeakBytes);
});

test('timings cover fresh foreground workers with two independent navigation requests', () => {
  for (const { snapshot, trials, memoryBudgetBytes } of Object.values(groups)) {
    if (!snapshot) continue;
    assert.ok(snapshot.estimatedPeakBytes <= memoryBudgetBytes);
    assert.ok(trials.length > 0);
    for (const t of trials) {
      assert.equal(t.status, 'qualified');
      assert.ok(t.foregroundThroughout && t.elapsedMs > 0);
      assert.ok(t.runtime.allocatorPeakBytes <= snapshot.estimatedPeakBytes);
      assert.equal(t.runtime.computeThreads, 10);
      assert.equal(t.navMs.length, 2);
    }
  }
  const { runs, shipped, final } = report.matchedTrainingOnly;
  assert.deepEqual(shipped, baseline);
  assert.equal(final.gameKey, shipped.gameKey);
  assert.equal(final.iterations, shipped.iterations);
  assert.equal(runs.length * 8, final.iterations);
  verifyStandard(final.quality);
  runs.forEach(({ from, shipped, final }, i) => {
    assert.equal(from, i * 8);
    assert.ok(shipped > 0 && final > 0);
  });
});

for (const [name, expected] of [['averageCodec', baseline], ['batchedAverageCodec', groups.series128.snapshot]]) {
  test(`decoded policies use the same source and preserve rare actions with conditional encoding (${name})`, () => {
    const { sourceSnapshot, sourceDenseAverageBytes, results } = report[name];
    assert.deepEqual(sourceSnapshot, expected);
    assert.equal(sourceDenseAverageBytes, expected.comboActionCells * 8);
    assert.equal(results.length, 6);
    for (const row of results) {
      assert.notEqual(row.strategyKey, expected.strategyKey);
      assert.ok(row.projectedDenseAverageBytes < sourceDenseAverageBytes);
      assert.equal(row.deltaNashConvBb, row.quality.nashConvBb - expected.quality.nashConvBb);
      assert.equal(row.quality.qualified, row.quality.nashConvBb <= row.quality.requestedTargetBb);
    }
    const compact = results.find(row => row.codec === 'conditional-sqrt-u16-frozen');
    const cumulative = results.find(row => row.codec === 'simplex-omit-last-u16-frozen');
    assert.equal(compact.projectedDenseAverageBytes, cumulative.projectedDenseAverageBytes);
    assert.ok(compact.projectedDenseAverageBytes < 0.15 * sourceDenseAverageBytes);
    assert.ok(compact.maxRowL1 < 0.0001);
    assert.equal(compact.zeroedPositiveRows, 0);
    assert.equal(compact.zeroedPositiveActions, 0);
    verifyStandard(compact.quality);
    assert.ok(cumulative.zeroedPositiveActions > 0);
    assert.ok(results.find(row => row.codec === 'node-u16').zeroedPositiveRows > 0);
  });
}

test('street-restricted deviations remain within the complete best response', () => {
  assert.equal(report.restrictedGainsBb.at(-1).unrestricted, groups.series128.snapshot.quality.nashConvBb);
  for (const { flopTurnOnly, riverOnly, unrestricted } of report.restrictedGainsBb) {
    assert.ok(flopTurnOnly >= 0 && flopTurnOnly <= unrestricted);
    assert.ok(riverOnly >= 0 && riverOnly <= unrestricted);
  }
  for (const board of ['mono', 'paired']) {
    const shorter = report.additionalFixtures[board + '64'];
    const longer = report.additionalFixtures[board + '128run'];
    assert.deepEqual(shorter, { ...longer, ranges: longer.ranges.map(range => range.slice(0, 64)) });
    assert.ok(longer.ranges.every(range => range.length === 128));
  }
  assert.equal(report.fullRangeTenLanePlan.maximumPrivateRows, 1176);
  assert.equal(report.fullRangeTenLanePlan.fits, false);
});
