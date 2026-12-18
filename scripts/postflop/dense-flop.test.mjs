import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { test } from 'node:test';

const study = name => JSON.parse(readFileSync(new URL('../../data/postflop/' + name + '.json', import.meta.url)));
const reference = study('wide-simplex-2026-12-16').browser;
const report = study('dense-flop-2026-12-17');

test('the measured wider flops reproduce the frozen native and browser decisions', () => {
  assert.deepEqual(report.options, reference.options);
  assert(report.crossOriginIsolated && report.hardwareConcurrency >= 10);
  assert.equal(report.baseline16.runtime.computeThreads, 8);
  assert.deepEqual(report.baseline16.snapshot, reference.fixtures[0].snapshot);
  assert.deepEqual(report.fixtures.map(f => f.id), reference.fixtures.map(f => f.id));
  for (const [i, { snapshot, handsPerSeat, compatibleDeals }] of report.fixtures.entries()) {
    const old = reference.fixtures[i];
    assert.deepEqual(snapshot, report.fixtures[i].native);
    assert.equal(handsPerSeat, old.handsPerSeat);
    assert.equal(compatibleDeals, old.compatibleDeals);
    // The two extra scratch pools change the projection, never policy bytes.
    assert(snapshot.estimatedPeakBytes > old.snapshot.estimatedPeakBytes);
    assert(snapshot.estimatedPeakBytes <= report.options.memoryBudgetBytes);
    assert.deepEqual({ ...snapshot, estimatedPeakBytes: old.snapshot.estimatedPeakBytes }, old.native.snapshot);
    assert(snapshot.quality.qualified && snapshot.quality.nashConvBb <= 0.01);
    assert.equal(snapshot.quality.requestedPotFraction, 0.005);
  }
});

test('all recorded workers and app submissions reached the same policy for their game', () => {
  assert.deepEqual(report.fixtures.map(f => f.samples.length), [30, 3]);
  for (const { snapshot, samples, form } of report.fixtures) {
    for (const [i, row] of samples.entries()) {
      assert.equal(row.trial, i);
      assert(row.foregroundThroughout && row.elapsedMs >= row.workerMs && row.workerMs > 0);
      assert.equal(row.computeThreads, 10);
      assert.equal(row.strategyKey, snapshot.strategyKey);
      assert.equal(row.iterations, snapshot.iterations);
      assert.equal(row.nashConvBb, snapshot.quality.nashConvBb);
      assert(row.allocatorPeakBytes <= snapshot.estimatedPeakBytes);
      assert(row.phases.trainingMs > 0 && row.phases.qualificationMs > 0);
      assert.equal(row.navMs.length, 2);
      assert(row.navMs.every(t => Number.isFinite(t) && t >= 0));
    }
    assert(form.length > 0);
    for (const sample of form) {
      assert.equal(sample.gameKey, snapshot.gameKey);
      assert.equal(sample.strategyKey, snapshot.strategyKey);
      assert(sample.formSeconds >= sample.workerSeconds && sample.workerSeconds > 0);
    }
  }
});

test('odd widths and the eight-lane path match fresh native snapshots', () => {
  assert.deepEqual(report.controls.map(c => [c.id, c.computeThreads]), [['15x13', 10], ['8x8', 8]]);
  for (const control of report.controls) {
    assert.deepEqual(control.snapshot, control.native);
    assert(control.snapshot.quality.qualified);
  }
});
