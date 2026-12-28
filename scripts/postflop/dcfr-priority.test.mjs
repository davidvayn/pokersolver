import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { test } from 'node:test';

const read = file => JSON.parse(readFileSync(
  new URL(`../../data/postflop/${file}`, import.meta.url),
));
const prior = read('dcfr-accelerated-2026-12-27.json');
const attribution = read('river-priority-attribution-2026-12-28.json');
const sum = xs => xs.reduce((a, b) => a + b, 0);
const close = (a, b) => assert.ok(Math.abs(a - b) < 1e-11, `${a} != ${b}`);

test('all 441 turn histories reconcile with the independent restricted responses', () => {
  assert.deepEqual(attribution.checkpoints.map(c => c.iterations), [64, 112, 120]);
  for (const c of attribution.checkpoints) {
    const reference = prior.restrictedResponseGainBb[c.iterations];
    assert.deepEqual(c.fullGainBb, reference.full);
    assert.deepEqual(c.throughTurnGainBb, reference.throughTurn);
    const rows = Object.entries(c.gainByBoundaryBb);
    assert.equal(rows.length, 441);
    const histories = new Map();
    for (const [path, columns] of rows) {
      const [flop, card, turn] = path.split(/ card:(\d+) /);
      const history = flop + ' / ' + turn;
      if (!histories.has(history)) histories.set(history, new Set());
      const id = Number(card);
      assert.ok(Number.isInteger(id) && id >= 0 && id < 52 && !attribution.board.includes(id));
      histories.get(history).add(id);
      assert.equal(columns.length, 3);
      assert.ok(columns.every(gain => Number.isFinite(gain) && gain >= -1e-13));
    }
    assert.equal(histories.size, 9);
    for (const cards of histories.values()) assert.equal(cards.size, 49);
    const combined = c.riverGainBb.combined;
    for (const i of [0, 1, 2]) close(sum(rows.map(([, columns]) => columns[i])), combined[i]);
    const added = sum(reference.full) - sum(reference.throughTurn);
    close(added, c.additionalRiverOptionBb);
    assert.ok(combined[1] <= added && added <= combined[2]);
    close(added + sum(c.fullReachTrunkSwitchCostBb), combined[2]);
    const ranked = rows.map(([, r]) => r[2]).sort((a, b) => b - a);
    for (const [count, share] of Object.entries(c.shareByTopIndividualBoundariesUnderFullBR)) {
      close(sum(ranked.slice(0, Number(count))) / combined[2], share);
    }
    const profile = rows.map(([, r]) => r[0]).sort((a, b) => b - a);
    close(sum(profile.slice(44)), c.fixedEarlierProfileNecessaryBound.residualRiverOnlyGainAfterPerfectlyFixingTop44Bb);
  }
});

test('ranking overlap counts refer to the same turn and the same betting history', () => {
  const keys = (t, count) => Object.entries(attribution.checkpoints.find(c => c.iterations === t).gainByBoundaryBb)
    .sort((a, b) => b[1][2] - a[1][2]).slice(0, count).map(([k]) => k);
  for (const { betweenIterations: [start, end], overlap } of attribution.topFullReachBoundaryOverlap) {
    for (const [k, expected] of Object.entries(overlap)) {
      const first = new Set(keys(start, Number(k)));
      assert.equal(keys(end, Number(k)).filter(name => first.has(name)).length, expected);
    }
  }
});

const report = read('dcfr-priority-2026-12-28.json');
test('the production comparison uses identical games and complete exact qualification', () => {
  const { production } = report;
  assert.equal(report.baselineRevision, attribution.sourceRevision);
  assert.notEqual(report.threadedWasmSha256, prior.threadedWasmSha256);
  assert.deepEqual(production.options, prior.production.options);
  assert.ok(production.complete && production.crossOriginIsolated && production.navigation);
  assert.equal(production.results.length, 3);
  for (const [i, width] of [512, 768, 1176].entries()) {
    const r = production.results[i];
    const s = r.snapshot;
    const old = prior.production.results[i].snapshot;
    const audit = report.verification[width];
    assert.equal(r.id, `flop-scale-high-r${width}-d100`);
    assert.equal(r.status, 'qualified');
    assert.ok(r.foregroundThroughout && audit.nativeSnapshotMatched);
    for (const field of ['gameKey', 'nodes', 'boardContexts', 'boardKernels', 'geometryNodes',
      'layout', 'comboActionCells', 'estimatedPeakBytes']) assert.equal(s[field], old[field]);
    assert.equal(s.algorithm, 'exact-flop-turn-river-weighted-dcfr-priority-v1');
    assert.notEqual(s.strategyKey, old.strategyKey);
    const q = s.quality;
    assert.equal(q.requestedPotFraction, 0.005);
    assert.equal(q.requestedTargetBb, 0.01);
    assert.equal(q.nashConvBb, sum(q.responseGainBb));
    for (const p of [0, 1]) {
      assert.equal(q.responseGainBb[p], Math.max(0, q.bestResponseValueBb[p] - q.profileValueBb[p]));
    }
    assert.ok(q.qualified && q.nashConvBb <= q.requestedTargetBb);
    assert.deepEqual(audit.nativeNashConvBbByIteration.at(-1), [s.iterations, q.nashConvBb]);
    assert.equal(audit.preflight.maximumPrivateRows, width);
    assert.equal(audit.preflight.gameKey, s.gameKey);
    assert.equal(audit.preflight.estimatedPeakBytes, s.estimatedPeakBytes);
    assert.ok(audit.preflight.fits && s.estimatedPeakBytes <= production.options.memoryBudgetBytes);
    assert.ok(r.runtime.allocatorPeakBytes <= s.estimatedPeakBytes);
    assert.ok(r.runtime.wasmMemoryBytes <= production.options.memoryBudgetBytes);
    assert.equal(r.runtime.computeThreads, 10);
    const { preparationMs, trainingMs, qualificationMs } = r.runtime.phases;
    assert.ok(preparationMs > 0 && trainingMs > 0 && qualificationMs > 0);
    assert.ok(r.elapsedMs >= preparationMs + trainingMs + qualificationMs);
    assert.equal(r.navMs.length, 2);
    assert.ok(r.navMs.every(t => t >= 0));
  }
  const full = production.results.at(-1).snapshot;
  assert.equal(report.developmentForm.gameKey, full.gameKey);
  assert.equal(report.developmentForm.strategyKey, full.strategyKey);
});

test('adaptive skipping and the 128-hand wager trials are isolated from the timed games', () => {
  const { experiments } = report;
  for (const row of Object.values(experiments)) {
    assert.equal(row.gameKey, experiments.rankctrl.gameKey);
    assert.ok(!report.production.results.some(r => r.snapshot.gameKey === row.gameKey));
  }
  const gap = name => experiments[name].nashConvBbByIteration.find(([n]) => n === 112)[1];
  assert.ok(gap('rankctrl') > 0.01 && gap('abcall') <= 0.01);
  assert.ok(gap('rankagg') > gap('rankctrl'));
});
