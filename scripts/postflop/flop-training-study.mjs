// Run serially on macOS. Always measure the complete train + recover process.
// Replaying a byte-identical recipe is an independent check, outside the clock.
import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { mkdtempSync, readFileSync, rmSync, writeFileSync, renameSync } from 'node:fs';
import { cpus, tmpdir } from 'node:os';
import { join } from 'node:path';
import { pathToFileURL } from 'node:url';
import { assess, measureBinary } from './recovery-study.mjs';

const binary = 'postflop-core/target/release/examples/cfrd_recovery';
const reference = 'data/postflop/recovery-child-reuse-2026-12-14.json';
const hash = path => createHash('sha256').update(readFileSync(path)).digest('hex');
const timing = ({ processMs, processPeakRssBytes }) => ({ processMs, processPeakRssBytes });

export function checkControl(train, control) {
  assert.equal(train.gameKey, control.train.gameKey);
  assert.equal(train.recipeKey, control.train.recipeKey);
  assert.equal(train.method, control.train.method);
  assert.deepEqual(train.options, control.train.options);
  assert.deepEqual(train.quality, control.checked.quality);
  assert(!train.failure);
  const t = train.training, old = control.train.training;
  assert(t.reuse && t.reuseChildren && t.reuseBasis && t.peakRetainedBytes <= 2 * 1024 * 1024);
  assert.equal(t.basisAttempts, t.basisHits + t.basisRestarts);
  for (const key of ['updates','cuts','childSolves','lpSuccesses','lpFallbacks','childLimitHits','worstChildErrorBb']) {
    assert.equal(t[key], old[key], key);
  }
  assert.equal(t.lpPivots + t.savedPivots + t.basisSavedPivots, old.lpPivots + old.savedPivots);
}

function controls(dir, original, record) {
  for (const control of JSON.parse(readFileSync(reference)).runs) {
    const {spot, frozenSha256} = control;
    const updates = control.train.options.trunkUpdates;
    const extra = updates === 512 ? [] : ['--raise-updates=' + updates];
    const file = join(dir, 'recipe');
    const before = [], after = [];
    const focus = ['flop-fresh-monotone','flop-unseen'].includes(spot);
    let train;
    for (let i = 0; i < (spot.startsWith('flop-') ? 3 : 1); i++) {
      const order = focus ? [original, binary] : [binary];
      if ((i + Number(spot === 'flop-unseen')) % 2) order.reverse();
      for (const exe of order) {
        const result = measureBinary(exe, 'train', spot, 'sequence', file, ...extra);
        assert.equal(hash(file), frozenSha256);
        checkControl(result, control);
        if (exe === binary) {
          train = result;
          after.push(timing(result));
        } else before.push(timing(result));
        console.error(spot, updates, exe === binary ? 'after' : 'before', result.processMs.toFixed(0));
      }
    }
    const checked = measureBinary(binary, 'replay', spot, 'sequence', file, '--audit', ...extra);
    const verdict = assess(train, checked, updates);
    assert.deepEqual(checked.quality, train.quality);
    assert.deepEqual(checked.audit, control.checked.audit);
    assert.deepEqual(verdict, control.sequenceVerdict);
    record({spot, updates, frozenSha256, before, after, train, audit:checked.audit, verdict});
  }
}

function main() {
  const [, , output, original] = process.argv;
  assert(output && original, 'expected OUTPUT_JSON BASELINE_EXECUTABLE');
  const report = {schema:'native-flop-training-v1', cpu:cpus()[0].model, binarySha256:hash(binary),
    originalSha256:hash(original), referenceSha256:hash(reference), runs:[]};
  assert.notEqual(report.binarySha256, report.originalSha256);
  const dir = mkdtempSync(join(tmpdir(), 'flop-study-'));
  const record = row => {
    report.runs.push(row);
    writeFileSync(output + '.part', JSON.stringify(report, null, 2) + '\n');
    renameSync(output + '.part', output);
  };
  try {
    controls(dir, original, record);
  } finally {
    rmSync(dir, {recursive:true, force:true});
  }
}

if (process.argv[1] && pathToFileURL(process.argv[1]).href === import.meta.url) main();
