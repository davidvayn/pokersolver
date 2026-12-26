import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { test } from 'node:test';

const load = name => JSON.parse(readFileSync(
  new URL(`../../data/postflop/dcfr-${name}.json`, import.meta.url),
));
const previous = load('five-outcomes-2026-12-25');
const report = load('seeded-2026-12-26');

test('the seeded solve changes training while retaining the game and both full best responses', () => {
  assert.equal(report.threadedWasmSha256.baseline, previous.threadedWasmSha256.current);
  assert.notEqual(report.threadedWasmSha256.seeded, report.threadedWasmSha256.baseline);
  for (const width of [128, 256]) {
    const { snapshots: { baseline, seeded }, memoryBudgetBytes } = report.production[width];
    assert.equal(memoryBudgetBytes, previous.production[width].memoryBudgetBytes);
    assert.deepEqual(baseline, previous.production[width].snapshot);
    for (const field of ['gameKey', 'nodes', 'comboActionCells', 'boardContexts', 'boardKernels']) {
      assert.equal(seeded[field], baseline[field]);
    }
    assert.notEqual(seeded.strategyKey, baseline.strategyKey);
    assert.equal(seeded.algorithm, 'exact-flop-turn-river-weighted-dcfr-seeded-f32x4-f64-v1');
    assert.ok(seeded.iterations <= 164 && seeded.iterations < baseline.iterations);
    const q = seeded.quality;
    assert.equal(q.requestedPotFraction, 0.005);
    assert.ok(q.qualified && q.nashConvBb <= 0.005 * q.startingPotBb);
    assert.equal(q.nashConvBb, q.responseGainBb[0] + q.responseGainBb[1]);
    for (const p of [0, 1]) {
      assert.equal(q.responseGainBb[p], q.bestResponseValueBb[p] - q.profileValueBb[p]);
    }
    const checks = report.nativeNashConvBbByIteration[width];
    assert.ok(checks[0][1] > q.requestedTargetBb);
    assert.deepEqual(checks.at(-1), [seeded.iterations, q.nashConvBb]);
    for (const [t, gap] of checks) {
      assert.deepEqual(report.browserNashConvBbByIteration[width].find(([i]) => i === t), [t, gap]);
    }
  }
});

test('fresh worker comparisons include setup, qualification and separate navigation timings', () => {
  for (const width of [128, 256]) {
    const { runs, snapshots } = report.production[width];
    for (const version of ['baseline', 'seeded']) {
      const trials = runs.filter(t => t.version === version);
      assert.equal(trials.filter(t => t.pauseSeconds === 0).length, 2);
      assert.equal(trials.filter(t => t.pauseSeconds === 70).length, width === 128 ? 1 : 0);
      for (const t of trials) {
        assert.equal(t.id, `flop-scale-high-r${width}-d100`);
        assert.equal(t.status, 'qualified');
        assert.equal(t.runtime.computeThreads, 10);
        assert.ok(t.foregroundThroughout && t.runtime.allocatorPeakBytes <= snapshots[version].estimatedPeakBytes);
        const phases = t.runtime.phases;
        assert.ok(phases.preparationMs > 0 && phases.trainingMs > 0 && phases.qualificationMs > 0);
        assert.ok(t.elapsedMs >= phases.trainingMs + phases.preparationMs + phases.qualificationMs);
        assert.equal(t.navMs.length, 2);
      }
    }
  }
  for (const key of ['gameKey', 'strategyKey']) {
    assert.equal(report.form[key], report.production[128].snapshots.seeded[key]);
  }
});
