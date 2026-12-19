import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { test } from 'node:test';

const read = file => JSON.parse(readFileSync(new URL('../../data/postflop/' + file, import.meta.url)));
const prior = read('batched-showdowns-2026-12-18.json');
const report = read('dcfr-runouts-2026-12-19.json');
const { flops } = report;

test('fused traversal and limited-memory replay preserve the original weighted snapshot', () => {
  for (const control of [flops.before, flops.traversalOnly, flops.tightBudget]) {
    assert.deepEqual(control.snapshot, prior.flops.weighted32.snapshot);
  }
  assert.equal(flops.tightBudget.memoryBudgetBytes, flops.before.snapshot.estimatedPeakBytes);
  assert(flops.tightBudget.memoryBudgetBytes < flops.series32.snapshot.estimatedPeakBytes);
  assert.deepEqual(report.scalarRivers.map(r => r.strategyKey), prior.scalarRivers.map(r => r.strategyKey));
});

test('runout training retains the games and passes the same exact stopping test', () => {
  for (const [name, previous] of Object.entries({
    series32: 'weighted32', series16: 'weighted16', paired32: 'paired32', mono32: 'monotone32',
  })) {
    const { snapshot, trials, memoryBudgetBytes, peakAllocatedBytes } = flops[name];
    const reference = prior.flops[previous].snapshot;
    const q = snapshot.quality;
    assert.equal(snapshot.gameKey, reference.gameKey);
    assert.equal(snapshot.comboActionCells, reference.comboActionCells);
    assert.notEqual(snapshot.strategyKey, reference.strategyKey);
    assert.equal(snapshot.algorithm, 'exact-flop-turn-river-weighted-dcfr-runout-f64-v1');
    assert.equal(q.requestedPotFraction, 0.005);
    assert(q.qualified && q.nashConvBb <= q.startingPotBb * 0.005);
    const checkpoints = report.nativeNashConvBbByIteration[name];
    assert.deepEqual(checkpoints.at(-1), [snapshot.iterations, q.nashConvBb]);
    assert(checkpoints.slice(0, -1).every(([, nash]) => nash > q.requestedTargetBb));
    assert(peakAllocatedBytes <= snapshot.estimatedPeakBytes && snapshot.estimatedPeakBytes <= memoryBudgetBytes);
    assert(trials.length && trials.every(r => r.elapsedMs > 0 && r.navMs.length === 2));
  }
  for (const [size, form] of Object.entries(report.formToResult)) {
    const { snapshot } = flops['series' + size];
    assert.equal(form.gameKey, snapshot.gameKey);
    assert.equal(form.strategyKey, snapshot.strategyKey);
  }
});
