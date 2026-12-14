// Same private holdings, bets and target in both algorithms. Dense supports
// larger ranges. No 8-hand truncation, synthetic quality or speed extrapolation.
import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import { createHash } from 'node:crypto';
import { mkdtempSync, readFileSync, rmSync, writeFileSync, renameSync, existsSync } from 'node:fs';
import { cpus, tmpdir } from 'node:os';
import { join } from 'node:path';
import { pathToFileURL } from 'node:url';
import { assess, measureBinary } from './recovery-study.mjs';

const binary = 'postflop-core/target/release/examples/cfrd_recovery';
export const spots = ['flop-fresh-high', 'flop-fresh-monotone',
  ...['high-r3','high-r4','high-d20','high-d100','high-r4-d20','monotone-r4-d20',
      'high-r8','high-r8-d100','high-r32','high-r32-d100','high-r64-d100'].map(s => 'flop-scale-' + s)];

function verifyDense(dense) {
  if (dense.failure) {
    assert.equal(dense.failure.code, 'memory-budget');
  } else {
    const q = dense.snapshot.quality;
    assert.equal(q.requestedTargetBb, 0.01);
    assert.equal(q.startingPotBb, 2);
    assert.equal(q.requestedPotFraction, 0.005);
    assert(Number.isFinite(q.nashConvBb) && q.nashConvBb >= -1e-10);
    assert.equal(q.qualified, q.nashConvBb <= q.requestedTargetBb);
    assert.equal(dense.gameKey, dense.snapshot.gameKey);
    assert(q.probabilityResidual <= 1e-12 && q.conservationResidualBb <= 1e-9);
  }
}

export function verifyScale({spot, dense, parallel, train, checked}) {
  assert(spots.includes(spot));
  verifyDense(dense);
  if (parallel) {
    verifyDense(parallel);
    if (parallel.snapshot && dense.snapshot) {
      assert.equal(parallel.gameKey, dense.gameKey);
      const a = dense.snapshot, b = parallel.snapshot;
      // The chance lanes require additional scratch. Refuse a serial rebuild.
      assert(b.estimatedPeakBytes > a.estimatedPeakBytes);
      if (a.iterations === b.iterations) {
        assert.equal(b.strategyKey, a.strategyKey);
        assert.deepEqual(b.quality, a.quality);
      } else assert(!a.quality.qualified || !b.quality.qualified);
    }
  }
  if (!train) {
    assert(/-r(32|64)/.test(spot));
    return;
  }
  if (train.failure?.kind === 'process-time-limit') {
    assert.equal(spot, 'flop-scale-high-r8-d100');
    assert(!train.quality && !train.training && !checked && !train.recipeKey);
    return {combinedPass:false};
  }
  if (dense.snapshot) assert.equal(train.gameKey, dense.gameKey);
  assert(train.training.peakRetainedBytes <= 2 * 1024 * 1024);
  if (train.failure?.kind === 'training-time-limit') {
    assert(train.training.updates < 512);
    assert(!train.quality && !checked && !train.recipeKey);
    return {combinedPass:false};
  }
  assert.deepEqual(train.quality, checked.quality);
  assert.deepEqual(train.failure, checked.failure);
  return assess(train, checked);
}

function measureTraining(exe, dir, row, budget) {
  const {spot} = row;
  const file = join(dir, spot);
  row.trainingBudgetMs = budget;
  const args = ['train', spot, 'sequence', file, '--budget-ms=' + budget];
  if (spot === 'flop-scale-high-r8-d100') {
    // One complete update can take minutes. Target the native process
    // directly so a timeout cannot leave an orphan behind a time wrapper.
    const start = performance.now();
    const proc = spawnSync(exe, args, {encoding:'utf8', timeout:budget, killSignal:'SIGKILL'});
    const processMs = performance.now() - start;
    if (proc.error?.code === 'ETIMEDOUT') {
      assert.equal(proc.signal, 'SIGKILL');
      assert(!existsSync(file));
      row.train = {processMs, failure:{kind:'process-time-limit'}};
      return;
    }
    assert.equal(proc.status, 0, String(proc.error ?? proc.stderr));
    row.train = {processMs, ...JSON.parse(proc.stdout)};
  } else row.train = measureBinary(exe, ...args);
  if (row.train.failure?.kind !== 'training-time-limit') {
    row.frozenSha256 = createHash('sha256').update(readFileSync(file)).digest('hex');
    row.checked = measureBinary(exe, 'replay', spot, 'sequence', file, '--audit');
  } else assert(!existsSync(file));
}

function main() {
  const output = process.argv[2];
  assert(output, 'expected OUTPUT_JSON');
  const extend = process.argv[3] === '--extend';
  const parallel = process.argv[3] === '--parallel';
  const retry = process.argv[3] === '--retry';
  const resume = process.argv[3] === '--resume';
  const report = parallel || extend || retry || resume ? JSON.parse(readFileSync(output)) : {schema:'native-flop-scale-v1', cpu:cpus()[0].model,
    binarySha256:createHash('sha256').update(readFileSync(binary)).digest('hex'), runs:[]};
  const dir = mkdtempSync(join(tmpdir(), 'flop-scale-'));
  const save = () => {
    writeFileSync(output + '.part', JSON.stringify(report, null, 2) + '\n');
    renameSync(output + '.part', output);
  };
  try {
    if (retry) {
      const exe = process.argv[4] ?? binary;
      assert.equal(createHash('sha256').update(readFileSync(exe)).digest('hex'), report.binarySha256);
      // Preserve the original timed-out sample. Retry only near-complete
      // trunks from scratch with twice their original budget.
      for (const row of report.runs) {
        if (row.train?.failure?.kind !== 'training-time-limit' || row.train.training.updates < 0.9 * 512) continue;
        const followup = {spot:row.spot};
        measureTraining(exe, dir, followup, row.trainingBudgetMs * 2);
        followup.verdict = verifyScale({...followup, dense:row.dense});
        row.followup = followup;
        console.error(row.spot, 'retry', followup.train.processMs.toFixed(), followup.train.quality?.nashConvBb,
          followup.verdict.combinedPass, followup.train.failure?.kind ?? '');
        save();
      }
      return;
    }
    if (parallel || extend) {
      const exe = process.argv[4] ?? binary;
      assert.deepEqual(report.runs.map(r => r.spot), spots);
      const digest = createHash('sha256').update(readFileSync(exe)).digest('hex');
      if (extend) assert.equal(digest, report.parallelBinarySha256);
      else report.parallelBinarySha256 = digest;
      assert.notEqual(report.binarySha256, report.parallelBinarySha256);
      // The coordinator handles one of the four chance lanes.
      process.env.RAYON_NUM_THREADS = '3';
      for (const row of report.runs) {
        if (extend && row.parallel.snapshot?.quality.qualified !== false) continue;
        const budget = row.denseBudgetMs * (extend ? 2 : 1);
        const result = measureBinary(exe, 'dense', row.spot, '--budget-ms=' + budget);
        verifyScale({...row, parallel:result});
        if (extend) row.extended = {budgetMs:budget, parallel:result};
        else row.parallel = result;
        console.error(row.spot, 'four lanes', result.processMs.toFixed(), result.snapshot?.quality.nashConvBb);
        save();
      }
      return;
    }
    if (resume) {
      assert.deepEqual(report.runs.map(r => r.spot), spots);
      assert.equal(createHash('sha256').update(readFileSync(binary)).digest('hex'), report.binarySha256);
    } else for (const spot of spots) {
      const denseBudgetMs = 90000;
      const dense = measureBinary(binary, 'dense', spot, '--budget-ms=' + denseBudgetMs);
      console.error(spot, 'dense', dense.processMs.toFixed(), dense.snapshot?.quality.nashConvBb, dense.failure ?? '');
      report.runs.push({spot, denseBudgetMs, dense});
      save();
    }
    for (const row of report.runs) {
      const {spot} = row;
      if (resume && row.train) {
        assert.deepEqual(row.verdict, verifyScale(row));
        continue;
      }
      if (!/-r(32|64)/.test(spot)) {
        measureTraining(binary, dir, row, spot.includes('-r8') ? 45000 : 120000);
      }
      row.verdict = verifyScale(row);
      if (row.train) console.error(spot, 'decomposed', row.train.processMs.toFixed(), row.train.training?.updates,
        row.train.quality?.nashConvBb, row.verdict.combinedPass, row.train.failure?.kind ?? '');
      save();
    }
  } finally {
    rmSync(dir, {recursive:true, force:true});
  }
}

if (process.argv[1] && pathToFileURL(process.argv[1]).href === import.meta.url) main();
