import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { test } from 'node:test';

const read = file => JSON.parse(readFileSync(
  new URL(`../../data/postflop/${file}`, import.meta.url),
));
const report = read('dcfr-accelerated-2026-12-27.json');
const baseline = read('dcfr-compact-2026-12-27.json');
const { production, diagnostics } = report;
const widths = [512, 768, 1176];

test('accelerated workers preserve the complete game and compact memory budget', () => {
  assert.equal(report.baselineFile, 'dcfr-compact-2026-12-27.json');
  assert.notEqual(report.threadedWasmSha256, baseline.threadedWasmSha256);
  assert.deepEqual(production.options, baseline.production.options);
  assert.equal(production.results.length, widths.length);
  for (const [i, width] of widths.entries()) {
    const { id, snapshot, runtime } = production.results[i];
    assert.equal(id, `flop-scale-high-r${width}-d100`);
    const earlier = baseline.production.results.find(t => t.id === id).snapshot;
    for (const field of ['gameKey', 'nodes', 'boardContexts', 'boardKernels', 'geometryNodes',
      'layout', 'comboActionCells', 'estimatedPeakBytes']) {
      assert.equal(snapshot[field], earlier[field], `${width}: ${field}`);
    }
    assert.equal(snapshot.algorithm, 'exact-flop-turn-river-weighted-dcfr-accelerated-v1');
    assert.notEqual(snapshot.strategyKey, earlier.strategyKey);
    const plan = report.verification[width].preflight;
    assert.equal(plan.gameKey, snapshot.gameKey);
    assert.equal(plan.maximumPrivateRows, width);
    assert.equal(plan.estimatedPeakBytes, snapshot.estimatedPeakBytes);
    assert.ok(plan.fits && plan.estimatedPeakBytes <= production.options.memoryBudgetBytes);
    assert.ok(runtime.allocatorPeakBytes <= plan.estimatedPeakBytes);
    assert.ok(runtime.wasmMemoryBytes <= production.options.memoryBudgetBytes);
  }
});

test('only a qualified full response check can deliver the timed frozen strategy', () => {
  assert.ok(production.complete && production.crossOriginIsolated && production.navigation);
  for (const [i, r] of production.results.entries()) {
    assert.ok(r.foregroundThroughout);
    assert.equal(r.status, 'qualified');
    assert.equal(r.runtime.computeThreads, 10);
    const { preparationMs, trainingMs, qualificationMs } = r.runtime.phases;
    assert.ok(preparationMs > 0 && trainingMs > 0 && qualificationMs > 0);
    assert.ok(r.elapsedMs >= preparationMs + trainingMs + qualificationMs);
    assert.equal(r.navMs.length, 2);
    assert.ok(r.navMs.every(t => t >= 0));
    const { quality: q, iterations } = r.snapshot;
    assert.equal(q.requestedPotFraction, 0.005);
    assert.equal(q.requestedTargetBb, 0.01);
    assert.ok(q.qualified && q.nashConvBb <= q.requestedTargetBb);
    for (const p of [0, 1]) {
      assert.equal(q.responseGainBb[p], Math.max(0, q.bestResponseValueBb[p] - q.profileValueBb[p]));
    }
    assert.equal(q.nashConvBb, q.responseGainBb[0] + q.responseGainBb[1]);
    const audit = report.verification[widths[i]];
    assert.equal(audit.nativeSnapshotMatched, true);
    assert.deepEqual(audit.nativeNashConvBbByIteration.at(-1), [iterations, q.nashConvBb]);
  }
  const full = production.results.at(-1).snapshot;
  assert.equal(report.developmentForm.gameKey, full.gameKey);
  assert.equal(report.developmentForm.strategyKey, full.strategyKey);
});

test('reduced river trials stay separate from production qualification', () => {
  const last = trial => trial.nashConvBbByIteration.at(-1)[1];
  assert.equal(diagnostics.thinFull.gameKey, production.results.at(-1).snapshot.gameKey);
  assert.equal(diagnostics.thinFull.period, 8);
  assert.ok(last(diagnostics.min0) <= 0.01);
  for (const trial of Object.values(diagnostics)) {
    if (trial.period > 1) assert.ok(last(trial) > 0.01);
  }
});

test('allowing deviations on later streets recovers the full response gains', () => {
  const { restrictedResponseGainBb, verification } = report;
  const { iterations, quality } = production.results.at(-1).snapshot;
  assert.deepEqual(restrictedResponseGainBb[iterations].full, quality.responseGainBb);
  for (const { flopOnly, throughTurn, full } of Object.values(restrictedResponseGainBb)) {
    for (const p of [0, 1]) {
      assert.ok(flopOnly[p] >= 0 && flopOnly[p] <= throughTurn[p]);
      assert.ok(throughTurn[p] <= full[p] && Number.isFinite(full[p]));
    }
  }
  for (const [t, gain] of verification[1176].nativeNashConvBbByIteration) {
    if (restrictedResponseGainBb[t]) {
      const [oop, ip] = restrictedResponseGainBb[t].full;
      assert.equal(oop + ip, gain);
    }
  }
});
