import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { test } from 'node:test';
import { assess } from './recovery-study.mjs';

const study = name => JSON.parse(readFileSync(new URL('../../data/postflop/' + name + '.json', import.meta.url)));
const { browser, recovery, controls } = study('wide-simplex-2026-12-16');
const [short, long] = study('dense-recovery-2026-12-15').recovery;

test('wide WASM workers and the form reproduce native Standard decisions', () => {
  assert(browser.crossOriginIsolated);
  assert.equal(browser.options.targetPotFraction, 0.005);
  const ids = ['flop-scale-high-r16-d100', 'flop-scale-high-r32-d100'];
  assert.deepEqual(browser.fixtures.map(f => f.id), ids);
  assert.deepEqual(browser.samples.map(s => s.id), [...ids, ...ids, ...ids]);
  for (const { id, snapshot, native, form } of browser.fixtures) {
    assert.deepEqual(snapshot, native.snapshot);
    assert.equal(native.prior.gameKey, snapshot.gameKey);
    assert.equal(native.prior.iterations, 576);
    assert(native.prior.quality.nashConvBb > 0.01);
    assert.equal(snapshot.iterations, 608);
    assert.equal(snapshot.quality.requestedTargetBb, 0.01);
    assert(snapshot.quality.qualified && snapshot.quality.nashConvBb <= 0.01);
    assert.equal(form.gameKey, snapshot.gameKey);
    assert.equal(form.strategyKey, snapshot.strategyKey);
    assert(form.formSeconds >= form.workerSeconds && form.workerSeconds > 0);
    for (const row of browser.samples.filter(s => s.id === id)) {
      assert.equal(row.status, 'qualified');
      assert(row.foregroundThroughout && row.elapsedMs > 0);
      assert.equal(row.runtime.computeThreads, 8);
      assert(row.runtime.allocatorPeakBytes <= browser.options.memoryBudgetBytes);
      for (const key of ['strategyKey', 'gameKey', 'iterations', 'quality']) {
        assert.deepEqual(row[key], snapshot[key]);
      }
      assert.equal(row.navMs.length, 2);
      assert(row.navMs.every(ms => Number.isFinite(ms) && ms >= 0));
    }
  }
  const archived = study('flop-scale-2026-12-14').runs.find(r => r.spot === ids[1]).parallel.snapshot;
  assert.equal(browser.fixtures[1].snapshot.strategyKey, archived.strategyKey);
  assert.deepEqual(browser.fixtures[1].snapshot.quality, archived.quality);
});

test('shorter speculative solves preserve the frozen strategy, work and independent audit', () => {
  const coldPivots = t => t.lpPivots + t.savedPivots + t.basisSavedPivots;
  for (const { sha, run } of [recovery.before, recovery.after]) {
    assert.equal(sha, long.frozenSha256);
    for (const field of ['gameKey', 'recipeKey', 'options', 'quality', 'audit']) {
      assert.deepEqual(run[field], long.checked[field]);
    }
    assert.deepEqual(assess(run, run, 768), long.verdict);
    assert(run.audit.combinedPass);
    const t = run.training;
    assert(t.peakRetainedBytes <= 2 * 1024 * 1024);
    assert.equal(t.basisAttempts, t.basisHits + t.basisRestarts);
    assert.equal(coldPivots(t), coldPivots(long.training));
    for (const key of ['childSolves', 'lpSuccesses', 'lpFallbacks', 'childLimitHits', 'worstChildErrorBb']) {
      assert.equal(t[key], long.training[key]);
    }
  }
  const before = recovery.before.run.training;
  const after = recovery.after.run.training;
  assert(after.payoffMisses < before.payoffMisses);
  assert(after.childHits > before.childHits);
});

test('the shorter replay still fails root quality and all earlier controls keep their verdicts', () => {
  const { sha, run } = recovery.negative;
  assert.equal(sha, short.frozenSha256);
  assert.equal(run.recipeKey, short.checked.recipeKey);
  assert.deepEqual(run.audit, short.checked.audit);
  assert.deepEqual(run.quality, short.checked.quality);
  assert.deepEqual(assess({ ...run, training: short.training }, run, 512), short.verdict);
  assert.equal(run.quality.qualified, false);
  const original = study('recovery-child-reuse-2026-12-14').runs;
  assert.deepEqual(controls, original.map(row => ({
    spot: row.spot, updates: row.train.options.trunkUpdates, sha: row.frozenSha256,
    policy: row.checked.audit.completeStrategyFingerprint, nashConvBb: row.checked.quality.nashConvBb,
    qualified: row.sequenceVerdict.combinedPass,
  })));
});
