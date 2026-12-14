import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { test } from 'node:test';
import { spots, verifyScale } from './flop-scale-study.mjs';

const evidence = name => JSON.parse(readFileSync(new URL('../../data/postflop/' + name + '-2026-12-14.json', import.meta.url)));
const report = evidence('flop-scale');

test('scale measurements use the same games and require all recovery gates', () => {
  assert.deepEqual(report.runs.map(r => r.spot), spots);
  assert.match(report.parallelBinarySha256, /^[a-f0-9]{64}$/);
  assert.notEqual(report.binarySha256, report.parallelBinarySha256);
  const controls = evidence('flop-training');
  for (const row of report.runs) {
    assert(row.parallel && row.dense);
    assert.deepEqual(verifyScale(row), row.verdict);
    if (row.extended) {
      assert.equal(row.parallel.snapshot.quality.qualified, false);
      assert.equal(row.extended.budgetMs, row.denseBudgetMs * 2);
      assert.deepEqual(verifyScale({...row, parallel:row.extended.parallel}), row.verdict);
    }
    if (!row.train) continue;
    if (row.followup) {
      assert.equal(row.train.failure.kind, 'training-time-limit');
      assert.equal(row.followup.spot, row.spot);
      assert.equal(row.followup.trainingBudgetMs, 2 * row.trainingBudgetMs);
      assert.deepEqual(verifyScale({...row.followup, dense:row.dense}), row.followup.verdict);
    }
    const control = controls.runs.find(c => c.spot === row.spot);
    if (control) {
      assert.equal(row.frozenSha256, control.frozenSha256);
      assert.deepEqual(row.checked.audit, control.audit);
    }
    if (row.checked) assert.match(row.frozenSha256, /^[a-f0-9]{64}$/);
    else {
      assert(['training-time-limit', 'process-time-limit'].includes(row.train.failure.kind));
      assert.equal(row.frozenSha256, undefined);
      assert(!row.verdict.combinedPass);
    }
  }
});

test('reject mismatched strategies and quality claims on a partial trunk', () => {
  const row = report.runs[0];
  const changed = structuredClone(row);
  changed.parallel.snapshot.strategyKey = 'other';
  assert.throws(() => verifyScale(changed));
  const partial = { gameKey:row.dense.gameKey, failure:{kind:'training-time-limit'},
    training:{updates:4, peakRetainedBytes:128} };
  const limited = {...row, train:partial, checked:undefined};
  assert.equal(verifyScale(limited).combinedPass, false);
  assert.throws(() => verifyScale({...limited, train:{...partial, quality:row.train.quality}}));
});
