import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { test } from 'node:test';

const load = file => JSON.parse(readFileSync(new URL('../../data/postflop/' + file, import.meta.url)));
const report = load('dcfr-parallel-2026-12-22.json');
const { groups, nativeNashConvBbByIteration: native } = report;
const previous = load('dcfr-batched-2026-12-21.json').groups;
const previous256 = load('dcfr-extended-2026-12-21.json').snapshots['256'];

function standard(s) {
  const q = s.quality;
  assert.equal(q.requestedPotFraction, 0.005);
  assert.equal(q.requestedTargetBb, q.startingPotBb * q.requestedPotFraction);
  assert.equal(q.nashConvBb, q.responseGainBb[0] + q.responseGainBb[1]);
  assert.ok(q.qualified && q.nashConvBb <= q.requestedTargetBb);
}

test('parallel updates preserve the full frozen strategy on the original batched range sizes', () => {
  for (const name of ['series128', 'series64', 'paired128run', 'mono128run']) {
    assert.deepEqual(groups[name].snapshot, previous[name].snapshot);
  }
  assert.deepEqual(groups.old128.snapshot, previous.series128.snapshot);
  assert.equal(report.formToResult.strategyKey, previous.series128.snapshot.strategyKey);
  assert.equal(report.formToResult.gameKey, previous.series128.snapshot.gameKey);
  assert.equal(groups.budget128.status, 'refused');
});

test('extended batching has a separate strategy identity and the same game and budget fallback', () => {
  const wide = groups.series256.snapshot;
  assert.equal(wide.algorithm, 'exact-flop-turn-river-weighted-dcfr-batched-extended-f32x4-f64-v1');
  for (const key of ['gameKey', 'nodes', 'geometryNodes', 'comboActionCells', 'boardContexts', 'boardKernels']) {
    assert.equal(wide[key], previous256[key]);
  }
  assert.notEqual(wide.strategyKey, previous256.strategyKey);
  assert.deepEqual(groups.old256.snapshot, previous256);
  assert.deepEqual(groups.fallback256.snapshot, previous256);
  assert.ok(groups.fallback256.memoryBudgetBytes < wide.estimatedPeakBytes);
});

test('complete worker solves pass both best responses and native replay under the requested memory cap', () => {
  for (const name of ['series128', 'series256', 'series64', 'paired128run', 'mono128run']) {
    const s = groups[name].snapshot;
    assert.deepEqual(native[name].at(-1), [s.iterations, s.quality.nashConvBb]);
  }
  for (const { snapshot, trials, memoryBudgetBytes } of Object.values(groups)) {
    if (!snapshot) continue;
    standard(snapshot);
    assert.ok(snapshot.estimatedPeakBytes <= memoryBudgetBytes);
    assert.ok(trials.length);
    for (const t of trials) {
      assert.equal(t.status, 'qualified');
      assert.ok(t.foregroundThroughout && t.elapsedMs > 0);
      assert.equal(t.runtime.computeThreads, 10);
      assert.ok(t.runtime.allocatorPeakBytes <= snapshot.estimatedPeakBytes);
      assert.equal(t.navMs.length, 2);
    }
  }
});

test('matched training covers equal work and records both 256-hand results at the new stopping point', () => {
  for (const width of [128, 256]) {
    const { runs, shipped, final } = report.matchedTrainingOnly[width];
    assert.equal(shipped.gameKey, final.gameKey);
    assert.equal(shipped.iterations, final.iterations);
    assert.equal(runs.length * 8, final.iterations);
    standard(shipped);
    standard(final);
    runs.forEach((t, i) => {
      assert.equal(t.from, i * 8);
      assert.ok(t.shipped > 0 && t.final > 0);
    });
    if (width === 128) {
      assert.deepEqual(final, shipped);
    } else {
      assert.deepEqual(shipped, previous256);
      const s = groups.series256.snapshot;
      const checkpoint = runs.find(r => r.from + 8 === s.iterations);
      assert.equal(checkpoint.final_bb, s.quality.nashConvBb);
      assert.ok(checkpoint.shipped_bb > s.quality.requestedTargetBb);
    }
  }
});

test('production worker alternates both complete WASM packages on the same weighted game', () => {
  const trials = report.production128;
  assert.deepEqual(trials.map(t => t.package), ['shipped', 'final', 'final', 'shipped']);
  for (const [i, t] of trials.entries()) {
    assert.equal(t.order, i);
    assert.equal(t.strategyKey, previous.series128.snapshot.strategyKey);
    assert.equal(t.status, 'qualified');
    assert.equal(t.runtime.computeThreads, 10);
    assert.ok(t.foregroundThroughout && t.elapsedMs > 0);
    assert.equal(t.navMs.length, 2);
  }
});

test('production worker selects the same qualified 256-hand policies by budget', () => {
  assert.deepEqual(report.production256.map(t => t.group), ['series256', 'fallback256', 'fallback256', 'series256']);
  for (const [i, t] of report.production256.entries()) {
    assert.equal(t.order, i);
    assert.equal(t.strategyKey, groups[t.group].snapshot.strategyKey);
    assert.equal(t.memoryBudgetBytes, groups[t.group].memoryBudgetBytes);
    assert.equal(t.status, 'qualified');
    assert.equal(t.runtime.computeThreads, 10);
    assert.ok(t.foregroundThroughout && t.elapsedMs > 0);
    assert.equal(t.navMs.length, 2);
  }
});
