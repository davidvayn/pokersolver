import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { test } from 'node:test';
import { checkControl } from './flop-training-study.mjs';

const evidence = name => JSON.parse(readFileSync(new URL('../../data/postflop/' + name + '-2026-12-14.json', import.meta.url)));

test('all archived strategies, both responses and the negative turn control survive the optimization', () => {
  const previous = evidence('recovery-child-reuse');
  const study = evidence('flop-training');
  assert.equal(study.runs.length, previous.runs.length);
  assert.notEqual(study.binarySha256, study.originalSha256);
  for (const [i, row] of study.runs.entries()) {
    const control = previous.runs[i];
    assert.equal(row.spot, control.spot);
    assert.equal(row.updates, control.train.options.trunkUpdates);
    assert.equal(row.frozenSha256, control.frozenSha256);
    checkControl(row.train, control);
    assert.deepEqual(row.audit, control.checked.audit);
    assert.deepEqual(row.verdict, control.sequenceVerdict);
    assert.equal(row.after.length, row.spot.startsWith('flop-') ? 3 : 1);
    assert.equal(row.before.length, ['flop-fresh-monotone','flop-unseen'].includes(row.spot) ? 3 : 0);
    for (const sample of [...row.before, ...row.after]) {
      assert(sample.processMs > 0 && sample.processPeakRssBytes > 0);
    }
  }
});
