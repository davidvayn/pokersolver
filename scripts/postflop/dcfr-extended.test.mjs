import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { test } from 'node:test';

const load = file => JSON.parse(readFileSync(new URL('../../data/postflop/' + file, import.meta.url)));
const report = load('dcfr-extended-2026-12-21.json');
const prior = load('dcfr-sustained-2026-12-20.json');
const { snapshots, groups, nativeNashConvBbByIteration } = report;

test('the wider fixture extends both weighted ranges in the same game', () => {
  const original = load('dcfr-wide-2026-12-19.json').fixtures[128];
  const { ranges, ...game } = report.fixture256;
  assert.deepEqual({ ...game, ranges: ranges.map(r => r.slice(0, 128)) }, original);
  for (const range of ranges) {
    assert.equal(range.length, 256);
    assert.equal(new Set(range.map(h => h.comboKey)).size, 256);
  }
  const previous = snapshots.previous256;
  assert.equal(snapshots[256].gameKey, previous.gameKey);
  assert.equal(snapshots[256].comboActionCells, previous.comboActionCells);
  assert.equal(snapshots[256].algorithm, 'exact-flop-turn-river-weighted-dcfr-extended-f64-v1');
  assert.notEqual(snapshots[256].strategyKey, previous.strategyKey);
  for (const width of [32, 64, 128]) {
    assert.deepEqual(snapshots[width], prior.flops['series' + width].snapshot);
  }
});

test('each measured worker result has a native replay and passes the full Standard check', () => {
  for (const width of [32, 64, 128, 256]) {
    const snapshot = snapshots[width], q = snapshot.quality;
    assert.equal(q.requestedPotFraction, 0.005);
    assert.equal(q.requestedTargetBb, 0.005 * q.startingPotBb);
    assert.equal(q.nashConvBb, q.responseGainBb[0] + q.responseGainBb[1]);
    assert(q.qualified && q.nashConvBb <= q.requestedTargetBb);
    assert.deepEqual(nativeNashConvBbByIteration[width].at(-1), [snapshot.iterations, q.nashConvBb]);
  }
  for (const width of [128, 256]) {
    const group = groups['series' + width], snapshot = snapshots[width];
    assert.equal(group.snapshotKey, String(width));
    assert(group.peakAllocatedBytes <= snapshot.estimatedPeakBytes);
    assert(snapshot.estimatedPeakBytes <= group.memoryBudgetBytes);
    assert.equal(report.defaultBudget[width].status, 'refused');
    assert(group.trials.length >= 2 && group.trials.every(row => row.navMs.length === 2));
    assert.equal(group.under10s, group.trials.filter(row => row.elapsedMs < 10_000).length);
  }
  assert.equal(groups.tight256.snapshotKey, 'previous256');
  assert.equal(groups.tight256.memoryBudgetBytes, snapshots.previous256.estimatedPeakBytes);
  assert(groups.tight256.memoryBudgetBytes < snapshots[256].estimatedPeakBytes);
  assert.equal(report.formToResult.strategyKey, snapshots[128].strategyKey);
  const { windows, updatesPerWindow } = report.trainingOnly[128];
  assert.equal(windows.length * updatesPerWindow, snapshots[128].iterations);
  windows.forEach((row, i) => {
    assert.equal(row.first, i % 2 ? 'shipped' : 'base');
    assert.equal(row.fromIteration, i * updatesPerWindow);
    assert(row.baseMs > 0 && row.shippedMs > 0);
  });
});
