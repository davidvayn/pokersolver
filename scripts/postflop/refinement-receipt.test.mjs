import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import { readFileSync } from 'node:fs';
import { test } from 'node:test';
import { fileURLToPath } from 'node:url';
import vm from 'node:vm';
import { gunzipSync } from 'node:zlib';

const receipt = name => JSON.parse(gunzipSync(readFileSync(
  new URL(`../../data/postflop/${name}-2026-12-30.json.gz`, import.meta.url))));
const control = receipt('expanded-tree');
const report = receipt('verified-refinement');
const { targetPotFraction, memoryBudgetBytes } = report.options;

function checkAudit(score, base, reference) {
  assert.equal(score.baseGameKey, base.gameKey);
  assert.equal(score.baseStrategyKey, base.strategyKey);
  assert.equal(score.expandedGameKey, reference.gameKey);
  assert.equal(score.expandedStrategyKey, reference.strategyKey);
  assert.ok(Math.abs(score.restrictedNashConvBb - base.quality.nashConvBb) < 1e-10);
  const added = score.addedResponseGainBb.reduce((sum, gain) => sum + gain, 0);
  assert.ok(Math.abs(score.restrictedNashConvBb + added - score.expandedNashConvBb) < 1e-10);
}

test('five foreground trials per spot qualify and activate the same verified policy within budget', () => {
  assert.deepEqual(report.options, { targetPotFraction: 0.005, memoryBudgetBytes: 2_000_000_000 });
  assert.ok(report.complete && report.crossOriginIsolated);
  assert.deepEqual(report.fixtures.map(item => item.id), ['flop-100bb-32', 'river-broad']);
  assert.equal(report.results.length, 10);
  for (const fixture of report.fixtures) {
    const { id } = fixture;
    const river = id === 'river-broad';
    const previous = control.results.find(row => row.id === id);
    assert.deepEqual(fixture, control.fixtures.find(item => item.id === id));
    const rows = report.results.filter(row => row.id === id);
    assert.deepEqual(rows.map(row => row.trial), [0, 1, 2, 3, 4]);
    for (const row of rows) {
      const { baseline, audit, apply, quality, memory } = row;
      const { reference, retainedPolicy, score } = audit;
      assert.equal(row.status, 'measured');
      assert.ok(row.foregroundThroughout && row.referenceMatch.game && row.referenceMatch.strategy);
      assert.equal(reference.gameKey, previous.baselineAudit.expandedSnapshot.gameKey);
      assert.deepEqual(baseline.snapshot, rows[0].baseline.snapshot);
      assert.deepEqual(reference, rows[0].audit.reference);
      assert.deepEqual(retainedPolicy, rows[0].audit.retainedPolicy);
      assert.deepEqual(apply.snapshot, retainedPolicy.snapshot);
      for (const snapshot of [baseline.snapshot, reference, apply.snapshot]) {
        assert.ok(snapshot.quality.qualified && snapshot.quality.attainedPotFraction <= targetPotFraction);
        assert.equal(snapshot.quality.requestedPotFraction, targetPotFraction);
      }
      checkAudit(score, baseline.snapshot, reference);
      assert.equal(quality.originalExpandedNashConvBb, score.expandedNashConvBb);
      const limit = targetPotFraction * score.startingPotBb;
      assert.ok(score.expandedNashConvBb > limit);
      if (river) {
        assert.equal(reference.strategyKey, previous.baselineAudit.expandedSnapshot.strategyKey);
        assert.equal(audit.riverTrials.length, 4);
        assert.ok(audit.riverTrials.every(trial => trial.audit.expandedNashConvBb > limit));
        assert.ok(apply.snapshot.nodes < reference.nodes);
        checkAudit(retainedPolicy.audit, apply.snapshot, reference);
        assert.equal(quality.refinedExpandedNashConvBb, retainedPolicy.audit.expandedNashConvBb);
      } else {
        assert.deepEqual(apply.snapshot, reference);
        assert.equal(quality.refinedExpandedNashConvBb, reference.quality.nashConvBb);
      }
      for (const actor of [0, 1]) {
        const sizes = retainedPolicy.additions.filter(size => size.actor === actor);
        assert.deepEqual(sizes.map(size => [size.kind, size.basisPoints]), river
          ? [['bet', 5000], ['bet', 15000], ['raise', 5000]] : [['bet', 15000]]);
      }
      assert.ok(quality.referenceTargetMet && quality.refinedExpandedNashConvBb < limit);
      assert.ok(memory.projectedCombinedPeakBytes <= memoryBudgetBytes && memory.allocatorPeakBytes <= memoryBudgetBytes);
      const measuredMs = baseline.elapsedMs + audit.elapsedMs + apply.elapsedMs;
      assert.ok(row.endToEndMs >= measuredMs && measuredMs > 0 && row.endToEndMs < 10_000);
      assert.equal(row.navigation.length, river ? 3 : 5);
      for (const nav of row.navigation) {
        assert.equal(nav.status, 'verified');
        assert.equal(nav.view.strategyKey, apply.snapshot.strategyKey);
        assert.deepEqual(nav.view.path, nav.path);
      }
    }
  }
});

// Optional independent replay. No browser timing constraint applies to the serial solver.
test('scalar WASM reproduces both frozen strategies and expanded comparisons', {
  skip: process.env.POSTFLOP_REFINEMENT_REPLAY !== '1',
}, async () => {
  const context = vm.createContext({});
  const runner = fileURLToPath(new URL('./expansion-browser-source.mjs', import.meta.url));
  vm.runInContext(execFileSync(process.execPath, [runner], { encoding: 'utf8' }), context);
  const { buildExpandedGame, applyExpansionBatch } = context.postflopExpansionHelpers;
  const wasm = await import('../../lib/postflop/pkg/postflop_core.js');
  wasm.initSync({ module: readFileSync(new URL('../../lib/postflop/pkg/postflop_core_bg.wasm', import.meta.url)) });
  for (const { id, game } of report.fixtures) {
    const { baseline, audit, apply } = report.results.find(row => row.id === id);
    const sessions = [];
    function solve(input, expected) {
      const trainingSchedule = game.board.length === 3 ? 'wide-flop-seeded' : undefined;
      const session = new wasm.RiverSession(JSON.stringify({ game: input, options: report.options, trainingSchedule }));
      sessions.push(session);
      for (let n = expected.iterations; n > 0; n -= 64) session.step(Math.min(n, 64));
      const frozen = JSON.parse(session.check());
      assert.equal(frozen.gameKey, expected.gameKey);
      assert.equal(frozen.strategyKey, expected.strategyKey);
      assert.deepEqual(frozen.quality, expected.quality);
      return session;
    }
    try {
      const base = solve(game, baseline.snapshot);
      const reference = solve(buildExpandedGame(game).game, audit.reference);
      assert.deepEqual(JSON.parse(base.audit_expanded(reference)), audit.score);
      if (audit.retainedPolicy.audit) {
        const revised = solve(applyExpansionBatch(game, audit.retainedPolicy.additions), apply.snapshot);
        assert.deepEqual(JSON.parse(revised.audit_expanded(reference)), audit.retainedPolicy.audit);
      }
    } finally {
      for (const session of sessions) session.free();
    }
  }
});
