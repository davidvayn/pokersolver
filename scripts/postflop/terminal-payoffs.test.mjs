import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { test } from 'node:test';

const read = name => JSON.parse(readFileSync(new URL('../../data/postflop/' + name + '.json', import.meta.url)));
const { browser, nativeNsPerCall } = read('terminal-payoffs-2026-12-18');
const reference = read('dense-flop-2026-12-17');

test('wide terminal measurements cover both revisions without imposing a timing threshold', () => {
  assert.deepEqual(Object.keys(nativeNsPerCall), ['32', '64', '128', '512', '1176']);
  for (const cases of Object.values(nativeNsPerCall)) {
    for (const name of ['fold', 'dense', 'sparse', 'single']) {
      for (const times of [cases[name].old, cases[name].new]) {
        assert.equal(times.length, 3);
        assert(times.every(t => Number.isFinite(t) && t > 0));
      }
    }
  }
});

test('the accelerated browser flops preserve both frozen strategies and quality checks', () => {
  assert.deepEqual(browser.options, reference.options);
  assert(browser.crossOriginIsolated);
  assert.deepEqual(browser.fixtures.map(f => f.id), reference.fixtures.map(f => f.id));
  for (const [i, f] of browser.fixtures.entries()) {
    assert.deepEqual(f.snapshot, reference.fixtures[i].snapshot);
    assert(f.foregroundThroughout && f.computeThreads === 10);
    assert(f.after.length && f.oldRepeat.length && f.newRepeat.length && f.form.length);
    for (const sample of [...(f.before ?? []), ...f.after, ...f.oldRepeat, ...f.newRepeat]) {
      assert(sample.allocatorPeakBytes <= f.snapshot.estimatedPeakBytes);
      assert(sample.elapsedMs >= sample.trainingMs + sample.qualificationMs);
      assert.equal(sample.navMs.length, 2);
    }
    for (const form of f.form) {
      assert.equal(form.gameKey, f.snapshot.gameKey);
      assert.equal(form.strategyKey, f.snapshot.strategyKey);
    }
  }
});

test('wide scalar river controls meet the original NashConv target and permit navigation', () => {
  assert.deepEqual(browser.rivers.map(r => r.id), Object.keys(nativeNsPerCall).map(n => 'river-' + n));
  for (const { snapshot, computeThreads, navMs } of browser.rivers) {
    assert.equal(computeThreads, 1);
    assert(snapshot.quality.qualified && snapshot.quality.nashConvBb <= 0.01);
    assert.equal(snapshot.quality.requestedPotFraction, browser.options.targetPotFraction);
    assert.equal(navMs.length, 2);
  }
});
