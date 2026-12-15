import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { test } from 'node:test';
import { assess } from './recovery-study.mjs';

const study = name => JSON.parse(readFileSync(new URL('../../data/postflop/' + name + '.json', import.meta.url)));
const report = study('dense-recovery-2026-12-15');
const previous = study('flop-scale-2026-12-14').runs;

test('dense probes preserve exact frozen decisions within each stopping schedule', () => {
  const { dense, browser } = report;
  const original = previous.find(r => r.spot === 'flop-scale-high-r8-d100').parallel.snapshot;
  assert.deepEqual(dense.snapshot, original);
  assert.equal(dense.samples.filter(s => s.build === 'candidate').length, 3);
  assert.equal(dense.samples.filter(s => s.build === 'baseline').length, 3);
  assert(dense.samples.every(s => s.processMs > 0 && s.peakRssBytes > 0));
  assert.equal(browser.snapshot.gameKey, original.gameKey);
  assert.equal(browser.snapshot.quality.requestedPotFraction, 0.005);
  assert(browser.snapshot.quality.qualified && browser.snapshot.quality.nashConvBb <= 0.01);
  assert(browser.crossOriginIsolated && browser.hardwareConcurrency >= 8);
  assert.equal(browser.initialProbe.strategyKey, browser.snapshot.strategyKey);
  assert(browser.fourLanePilot.every(sample => sample.computeThreads === 4));
  assert.equal(browser.formSamples.length, 30);
  assert(browser.formSamples.every(s => s.foregroundThroughout && s.formSeconds > 0 && s.workerSeconds > 0));
  assert.equal(browser.samples.length, 30);
  for (const sample of browser.samples) {
    assert.equal(sample.strategyKey, browser.snapshot.strategyKey);
    assert.equal(sample.nashConvBb, browser.snapshot.quality.nashConvBb);
    assert.equal(sample.iterations, browser.snapshot.iterations);
    assert.equal(sample.computeThreads, 8);
    assert(sample.foregroundThroughout && sample.elapsedMs > 0);
    assert.equal(sample.navMs.length, 2);
    assert(sample.navMs.every(v => Number.isFinite(v) && v >= 0));
  }
});

test('the serial browser control matches the native two-hand strategy and responses', () => {
  const { scalarControl } = report.browser;
  const native = previous.find(r => r.spot === 'flop-fresh-high').parallel.snapshot;
  assert.equal(scalarControl.computeThreads, 1);
  assert.equal(scalarControl.snapshot.gameKey, native.gameKey);
  assert.equal(scalarControl.snapshot.strategyKey, native.strategyKey);
  assert.deepEqual(scalarControl.snapshot.quality, native.quality);
});

test('all earlier control recipes retain the same policies and verdicts', () => {
  const original = study('recovery-child-reuse-2026-12-14').runs;
  assert.deepEqual(report.controls, original.map(row => ({
    spot: row.spot,
    updates: row.train.options.trunkUpdates,
    sha: row.frozenSha256,
    policy: row.checked.audit.completeStrategyFingerprint,
    nashConvBb: row.checked.quality.nashConvBb,
    qualified: row.sequenceVerdict.combinedPass,
  })));
});

test('retaining geometry preserves work and errors on both deep textures', () => {
  assert.deepEqual(report.geometry.map(r => r.spot), ['flop-scale-high-r4-d20','flop-scale-monotone-r4-d20']);
  for (const {baseline, candidate} of report.geometry) {
    for (const field of ['updates','childSolves','childLimitHits','worstChildErrorBb','lpSuccesses','lpFallbacks','coldPivots']) {
      assert.equal(candidate[field], baseline[field]);
    }
    assert.equal(candidate.updates, 1);
    assert.equal(candidate.geometryHits + candidate.geometryMisses, candidate.childSolves);
    assert.equal(candidate.geometryMisses, 3);
    assert(candidate.geometryMisses < baseline.geometryMisses);
    assert(candidate.peakRetainedBytes <= 2 * 1024 * 1024);
  }
});

test('recovered four-hand strategy passes safety before it passes root quality', () => {
  const old = previous.find(r => r.spot === 'flop-scale-high-r4').followup;
  const [replay, longer] = report.recovery;
  assert.equal(replay.frozenSha256, old.frozenSha256);
  assert.deepEqual(replay.originalFailure, old.train.failure);
  assert.equal(replay.checked.recipeKey, old.train.recipeKey);
  assert.notEqual(longer.checked.recipeKey, replay.checked.recipeKey);
  for (const row of [replay, longer]) {
    const {checked, training} = row;
    assert.equal(checked.gameKey, old.train.gameKey);
    const updates = row === replay ? 512 : 768;
    assert.deepEqual(checked.options, {...old.train.options, trunkUpdates:updates});
    const verdict = assess({...checked, training}, checked, updates);
    assert.deepEqual(row.verdict, verdict);
    assert(verdict.trainingPass && verdict.recoveryPass);
    assert(checked.audit.gadgetSafetyPass && checked.audit.cfvSafetyPass);
    assert.equal(checked.audit.cutsVerified, training.cuts);
    assert.equal(checked.audit.gadgetsVerified, 2 * training.cuts);
    assert(Math.abs(checked.audit.nashConvBb - checked.quality.nashConvBb) <= 1e-10);
    assert(checked.recovery.lp.riverStrongPivotSuccesses > 0);
    assert.equal(checked.recovery.lp.riverRetryExhausted, 0);
    assert.equal(verdict.nashPass, row === longer);
    assert.equal(verdict.combinedPass, row === longer);
  }
});
