import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { test } from 'node:test';
import { measureTrainingPair } from './dcfr-training-pair.mjs';

function setup(keys = {}) {
  const log = [];
  function make(name) {
    let iterations = 0;
    return {
      step(n) { log.push([name, n]); iterations += n; },
      check() {
        log.push([name, 'check']);
        return JSON.stringify({ gameKey: 'g', strategyKey: 's', iterations, ...keys[name] });
      },
    };
  }
  return { log, sessions: { baseline: make('baseline'), candidate: make('candidate') } };
}

test('paired training alternates, includes the partial last batch and checks after all training', () => {
  const { sessions, log } = setup();
  const r = measureTrainingPair(sessions, { iterations: 20, candidateFirst: true });
  assert.deepEqual(log, [
    ['candidate', 8], ['baseline', 8], ['baseline', 8], ['candidate', 8],
    ['candidate', 4], ['baseline', 4], ['baseline', 'check'], ['candidate', 'check'],
  ]);
  assert.ok(r.identical);
  for (const key of ['candidate', 'baseline']) {
    assert.equal(r.totalMs[key], r.runs.reduce((sum, run) => sum + run[key], 0));
  }
});

test('paired training distinguishes strategy drift from an invalid comparison', () => {
  const { sessions } = setup({ candidate: { strategyKey: 'other' } });
  assert.equal(measureTrainingPair(sessions, { iterations: 8 }).identical, false);
  assert.throws(() => measureTrainingPair(setup().sessions, { iterations: 8, batch: 0 }), RangeError);
  const mismatch = setup({ baseline: { gameKey: 'other' } });
  assert.throws(() => measureTrainingPair(mismatch.sessions, { iterations: 8 }), /Incompatible/);
});

const load = file => JSON.parse(readFileSync(new URL('../../data/postflop/' + file, import.meta.url)));
const previous = load('dcfr-river-checks-2026-12-22.json');
const study = load('dcfr-training-cost-2026-12-23.json');

test('both production packages match the qualified strategy at each width', () => {
  assert.equal(study.threadedWasmSha256.production, previous.threadedWasmSha256.current);
  assert.notEqual(study.threadedWasmSha256.production, study.threadedWasmSha256.mask);
  for (const width of [128, 256]) {
    const control = previous.groups['series' + width];
    for (const version of ['baseline', 'mask']) {
      const { snapshot, memoryBudgetBytes, runs } = study.production[width][version];
      assert.deepEqual(snapshot, control.snapshot);
      assert.equal(memoryBudgetBytes, control.memoryBudgetBytes);
      assert.ok(snapshot.quality.qualified && snapshot.quality.nashConvBb <= 0.01);
      assert.equal(snapshot.quality.requestedPotFraction, 0.005);
      assert.equal(runs.length, width === 128 ? 3 : 2);
      for (const run of runs) {
        assert.equal(run.status, 'qualified');
        assert.equal(run.runtime.computeThreads, 10);
        assert.ok(run.foregroundThroughout && run.runtime.phases.trainingMs > 0);
        assert.ok(run.elapsedMs >= run.runtime.phases.trainingMs);
        assert.ok(run.runtime.allocatorPeakBytes <= snapshot.estimatedPeakBytes);
        assert.equal(run.navMs.length, 2);
      }
    }
  }
});

test('extra terminal work does not change the screened or final results', () => {
  assert.deepEqual(study.pairedCheck128.map(r => r.candidateFirst), [false, true]);
  for (const r of [...Object.values(study.fullTraining128), ...study.pairedCheck128]) {
    assert.equal(r.iterations, 196);
    assert.equal(r.blocksMs.length, Math.ceil(r.iterations / 8));
    assert.deepEqual(r.snapshot, study.production[128].baseline.snapshot);
    for (const [i, key] of ['baseline', 'candidate'].entries()) {
      assert.equal(r.blocksMs.reduce((sum, row) => sum + row[i], 0), r.totalMs[key]);
    }
  }
  for (const width of [128, 256]) {
    for (const tag of ['extraCheck', 'extraWagers']) {
      const r = study.partialTraining[width][tag];
      assert.equal(r.sameSnapshot, true);
      assert.equal(r.updates, 8 * r.blocksMs.length);
      assert.equal(r.baselineNashConvBb, r.candidateNashConvBb);
      assert.ok(r.candidateNashConvBb > 0.01);
    }
  }
});

test('the time samples span the full run and count each turn job once', () => {
  let last = 0;
  for (const sample of study.profile128) {
    assert.equal(sample.riverSamples, sample.seat0Samples + sample.seat1Samples);
    assert.equal(sample.jobs0, 3 * 49 * (sample.end - last));
    assert.equal(sample.jobs1, sample.jobs0);
    last = sample.end;
  }
  assert.equal(last, study.production[128].baseline.snapshot.iterations);
});

test('the real-history experiment exercised the paired path on the original game', () => {
  const { staged, reuse, coverage, shippedWorker, reuseWorker } = study.sameBoard128;
  const snapshot = study.production[128].baseline.snapshot;
  for (const pair of [staged, reuse]) {
    assert.deepEqual(pair.map(r => r.candidateFirst), [false, true]);
    for (const r of pair) assert.deepEqual(r.snapshot, snapshot);
  }
  for (const r of coverage) assert.ok(r.pairs > 0 && r.single > 0);
  for (const runs of [shippedWorker, reuseWorker]) {
    assert.equal(runs.length, 2);
    for (const r of runs) {
      assert.ok(r.foregroundThroughout && r.status === 'qualified');
      assert.equal(r.runtime.computeThreads, 10);
    }
  }
});
