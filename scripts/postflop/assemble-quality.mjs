// Combine measured reports without silently retargeting the frozen benchmark.
import assert from 'node:assert/strict';
import { readFileSync, writeFileSync } from 'node:fs';
import { createHash } from 'node:crypto';
import os from 'node:os';

const [baselineFile, quickFile, matrixFile, outputFile] = process.argv.slice(2);
assert.ok(outputFile, 'Usage: assemble-quality.mjs BASELINE QUICK MATRIX OUTPUT');
const read = file => JSON.parse(readFileSync(file, 'utf8'));
const hash = file => createHash('sha256').update(readFileSync(file)).digest('hex');
const baseline = read(baselineFile), quick = read(quickFile), matrix = read(matrixFile);
for (const [report, target] of [[baseline, 0.005], [quick, 0.02], [matrix, 0.02]]) {
  assert.equal(report.complete, true);
  assert.equal(report.options.targetPotFraction, target);
  assert.equal(report.options.memoryBudgetBytes, 2_000_000_000);
  for (const row of report.results) {
    assert.equal(row.foregroundThroughout, true, 'hidden/unknown trials cannot qualify');
    if (row.status !== 'qualified') continue;
    assert.equal(row.snapshot.quality.qualified, true);
    assert.equal(row.snapshot.quality.requestedPotFraction, target);
    assert.ok(row.snapshot.quality.nashConvBb <= row.snapshot.quality.requestedTargetBb);
    assert.ok(row.runtime.allocatorPeakBytes <= report.options.memoryBudgetBytes);
  }
}
assert.equal(matrix.results.length, 24);
assert.equal(new Set(matrix.results.map(r => r.id)).size, 24);
const median = values => [...values].sort((a,b) => a-b)[Math.floor(values.length/2)];
const comparisons = baseline.results.map(old => {
  const rows = quick.results.filter(row => row.id === old.id);
  assert.equal(old.status, 'qualified');
  assert.equal(rows.length, 3);
  for (const row of rows) {
    assert.equal(row.status, 'qualified');
    assert.equal(row.snapshot.gameKey, old.snapshot.gameKey);
    assert.equal(row.snapshot.strategyKey, rows[0].snapshot.strategyKey);
  }
  const medianMs = median(rows.map(r => r.elapsedMs));
  return { id: old.id, baselineUpdates: old.snapshot.iterations,
    quickUpdates: rows[0].snapshot.iterations, baselineMs: old.elapsedMs,
    quickMedianMs: medianMs, quickMaxMs: Math.max(...rows.map(r => r.elapsedMs)),
    reductionFraction: 1 - medianMs / old.elapsedMs,
    baselineAttainedPotFraction: old.snapshot.quality.attainedPotFraction,
    quickAttainedPotFraction: rows[0].snapshot.quality.attainedPotFraction };
});
const qualified = matrix.results.filter(r => r.status === 'qualified');
const report = {
  schema: 'postflop-interactive-quality-tradeoff-v1', recordedAt: '2026-12-08',
  baselineCommit: 'd165dc37ef6df4a290f301d312bb3ce7a5c178c0',
  host: {cpu: os.cpus()[0].model, logicalCores: os.cpus().length, memoryBytes: os.totalmem(), browser: quick.userAgent},
  provenance: Object.fromEntries(['data/postflop/benchmark-v1.json','lib/postflop/worker.ts',
    'lib/postflop/quality.ts','lib/postflop/pkg/manifest.json','lib/postflop/pkg-threaded/manifest.json']
    .map(file => [file, hash(file)])),
  methodology: {
    measurement: quick.measurement,
    execution: 'Real app worker; release WASM in isolated headless Chrome; serial foreground trials without concurrent builds/tests. HTTP assets warm, fresh worker per solve.',
    comparison: 'Same inputs, explicitly different stopping tolerances. One baseline trial versus three quick trials; sequential, not randomized/interleaved. Exploratory timing, not population p90 proof.',
    unchanged: 'Exact f64 training, complete configured tree, both information-set best responses, card removal, probability/conservation checks and memory budget.',
    stopping: 'Quick study 2%; core/audit default and original frozen benchmark 0.5%. Earlier 12/16/24/48 checkpoints prevent overtraining; multi-million-cell trees skip transient checks at 1 and 8.',
    notClaimed: 'No full-workload 90% timing acceptance, whole-browser 2GB guarantee, full-hand exploitability improvement or retargeting of historical accepted artifacts.'
  },
  comparisons,
  matrixSummary: { inputs: 24, qualified: qualified.length,
    under10s: qualified.filter(r => r.elapsedMs <= 10000).length,
    refused: matrix.results.filter(r => r.status === 'refused').length,
    measurementLimits: matrix.results.filter(r => r.status === 'measurement-limit').length,
    fullWorkloadQualified: false, originalHalfPercentGateRetested: false },
  baseline, quick, matrix,
};
writeFileSync(outputFile, JSON.stringify(report, null, 2) + '\n');
console.log(JSON.stringify({comparisons, matrixSummary: report.matrixSummary}));
