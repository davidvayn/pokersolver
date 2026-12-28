import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { test } from 'node:test';

const report = JSON.parse(readFileSync(
  new URL('../../data/postflop/dcfr-compact-2026-12-27.json', import.meta.url),
));
const { production, previousSession, verification, game, comboKeys } = report;
const widths = [384, 512, 768, 1176];

test('compact flop measurements cover exact legal ranges and retain every action cell', () => {
  assert.deepEqual(game.board, [48, 37, 22]);
  const keys = new Set();
  for (let hi = 1; hi < 52; hi++) {
    for (let lo = 0; lo < hi; lo++) {
      if (!game.board.includes(lo) && !game.board.includes(hi)) keys.add(hi * (hi - 1) / 2 + lo);
    }
  }
  assert.equal(keys.size, 1176);
  assert.equal(production.results.length, widths.length);
  assert.deepEqual(production.options, { targetPotFraction: 0.005, memoryBudgetBytes: 2 ** 31 });
  for (const [i, width] of widths.entries()) {
    const ranges = width === keys.size ? [[...keys], [...keys]] : comboKeys[width];
    assert.equal(ranges.length, 2);
    for (const range of ranges) {
      assert.equal(range.length, width);
      assert.equal(new Set(range).size, width);
      assert.ok(range.every(k => keys.has(k)));
    }
    const { id, snapshot } = production.results[i];
    assert.equal(id, `flop-scale-high-r${width}-d100`);
    const { 'wide-flop': dense, 'wide-flop-compact': compact } = verification[width].preflight;
    for (const plan of [dense, compact]) {
      assert.equal(plan.gameKey, snapshot.gameKey);
      assert.equal(plan.maximumPrivateRows, width);
      assert.equal(plan.publicNodesUpperBound, snapshot.nodes);
      assert.equal(plan.comboActionCellsUpperBound, snapshot.comboActionCells);
      assert.equal(plan.memoryBudgetBytes, production.options.memoryBudgetBytes);
    }
    assert.equal(dense.fits, width === 384);
    assert.ok(compact.fits);
    assert.equal(compact.workerThreads, 10);
    assert.equal(compact.estimatedPeakBytes, snapshot.estimatedPeakBytes);
    assert.equal(snapshot.comboActionCells, 298424 * width);
    assert.equal(snapshot.boardContexts, 1 + 49 + 49 * 48);
    assert.equal(snapshot.boardKernels, 1 + 49 + 1176);
  }
});

test('each fresh browser worker delivers a fully checked strategy matching native Rust', () => {
  assert.ok(production.complete && production.crossOriginIsolated && production.navigation);
  for (const [i, row] of production.results.entries()) {
    const { runtime, snapshot, navMs } = row;
    assert.equal(row.status, 'qualified');
    assert.ok(row.foregroundThroughout);
    assert.equal(snapshot.algorithm, 'exact-flop-turn-river-weighted-dcfr-compact-v1');
    assert.equal(snapshot.layout, 'shared-betting-geometry-distinct-history-i16-u16-v1');
    assert.equal(runtime.computeThreads, 10);
    assert.ok(runtime.allocatorPeakBytes <= snapshot.estimatedPeakBytes);
    assert.ok(runtime.wasmMemoryBytes <= production.options.memoryBudgetBytes);
    const { preparationMs, trainingMs, qualificationMs } = runtime.phases;
    assert.ok(preparationMs > 0 && trainingMs > 0 && qualificationMs > 0);
    assert.ok(row.elapsedMs >= preparationMs + trainingMs + qualificationMs);
    assert.ok(navMs.length >= 2 && navMs.every(t => t >= 0));
    const q = snapshot.quality;
    assert.equal(q.requestedPotFraction, 0.005);
    assert.equal(q.requestedTargetBb, 0.01);
    assert.ok(q.qualified && q.nashConvBb <= q.requestedTargetBb);
    assert.equal(q.nashConvBb, q.responseGainBb[0] + q.responseGainBb[1]);
    for (const p of [0, 1]) {
      assert.equal(q.responseGainBb[p], q.bestResponseValueBb[p] - q.profileValueBb[p]);
    }
    const audit = verification[widths[i]];
    assert.equal(audit.nativeSnapshotMatched, true);
    assert.deepEqual(audit.nativeNashConvBbByIteration.at(-1), [snapshot.iterations, q.nashConvBb]);
  }
  const previous = previousSession.results.find(row => row.id === 'flop-384');
  const current = production.results[0];
  assert.equal(previous.snapshot.gameKey, current.snapshot.gameKey);
  assert.equal(previous.snapshot.comboActionCells, current.snapshot.comboActionCells);
  assert.ok(current.runtime.allocatorPeakBytes < previous.runtime.allocatorPeakBytes);
  assert.ok(current.elapsedMs < previous.elapsedMs);
  const full = production.results.at(-1).snapshot;
  assert.equal(report.developmentForm.gameKey, full.gameKey);
  assert.equal(report.developmentForm.strategyKey, full.strategyKey);
});
