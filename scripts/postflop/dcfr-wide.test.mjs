import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { test } from 'node:test';

const read = name => JSON.parse(readFileSync(new URL('../../data/postflop/' + name, import.meta.url)));
const previous = read('dcfr-runouts-2026-12-19.json');
const report = read('dcfr-wide-2026-12-19.json');
const { fixtures, flops, nativeNashConvBbByIteration } = report;

test('dense training preserves both exact games, the requested tolerance and replay identity', () => {
  for (const size of [64, 128]) {
    const before = flops['before' + size], after = flops['series' + size];
    assert.equal(after.snapshot.gameKey, before.snapshot.gameKey);
    assert.equal(after.snapshot.comboActionCells, before.snapshot.comboActionCells);
    assert.equal(after.memoryBudgetBytes, before.memoryBudgetBytes);
    assert.notEqual(after.snapshot.strategyKey, before.snapshot.strategyKey);
    for (const range of fixtures[size].ranges) {
      assert.equal(range.length, size);
      assert.equal(new Set(range.map(h => h.comboKey)).size, size);
    }
  }
  for (const seat of [0, 1]) {
    assert.deepEqual(fixtures[128].ranges[seat].slice(0, 64), fixtures[64].ranges[seat]);
  }
  for (const name of ['series64', 'series128', 'paired64', 'mono64']) {
    const { snapshot, memoryBudgetBytes, peakAllocatedBytes, trials } = flops[name];
    const q = snapshot.quality;
    assert.equal(snapshot.algorithm, 'exact-flop-turn-river-weighted-dcfr-dense-f64-v1');
    assert.equal(q.requestedPotFraction, 0.005);
    assert.equal(q.requestedTargetBb, q.startingPotBb * 0.005);
    assert(q.qualified && q.nashConvBb <= q.requestedTargetBb);
    assert.equal(q.nashConvBb, q.responseGainBb[0] + q.responseGainBb[1]);
    assert.deepEqual(nativeNashConvBbByIteration[name].at(-1), [snapshot.iterations, q.nashConvBb]);
    assert(peakAllocatedBytes <= snapshot.estimatedPeakBytes && snapshot.estimatedPeakBytes <= memoryBudgetBytes);
    assert(trials.length && trials.every(r => r.elapsedMs > 0 && r.navMs.length === 2));
  }
  for (const key of ['strategyKey', 'gameKey']) {
    assert.equal(report.formToResult[key], flops.series64.snapshot[key]);
  }
});

test('budget fallback and smaller games retain prior snapshots', () => {
  assert.deepEqual(flops.series32.snapshot, previous.flops.series32.snapshot);
  assert.deepEqual(flops.tight64.snapshot, flops.before64.snapshot);
  assert.equal(flops.tight64.memoryBudgetBytes, flops.before64.snapshot.estimatedPeakBytes);
  assert(flops.tight64.memoryBudgetBytes < flops.series64.snapshot.estimatedPeakBytes);
  assert.equal(report.defaultBudget128.status, 'refused');
  assert.match(report.defaultBudget128.message, /memory-budget.*536870912/);
  assert.deepEqual(report.scalarRivers.map(r => r.strategyKey), previous.scalarRivers.map(r => r.strategyKey));
});

test('the shipped threaded binary reproduces the measured strategy and quality across runs', () => {
  for (const hash of Object.values(report.threadedWasmSha256)) assert.match(hash, /^[0-9a-f]{64}$/);
  for (const result of [report.initialFormToResult, report.postBuildFormToResult]) {
    assert.equal(result.strategyKey, flops.series64.snapshot.strategyKey);
  }
  for (const n of [64, 128]) {
    assert.deepEqual(flops['final' + n].snapshot, flops['series' + n].snapshot);
    assert.deepEqual(flops['rested' + n].snapshot, flops['series' + n].snapshot);
  }
  assert.deepEqual(flops.restedFallback.snapshot, flops.before64.snapshot);
});
