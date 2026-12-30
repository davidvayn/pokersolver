import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { test } from 'node:test';
import { gunzipSync } from 'node:zlib';

const report = JSON.parse(gunzipSync(readFileSync(new URL('../../data/postflop/expanded-tree-2026-12-30.json.gz', import.meta.url))));
const trials = id => report.results.filter(row => row.id === id);

test('ordinary solves retain identical frozen strategies before and after adding the opt-in audit', () => {
  const { before, after } = report.ordinarySolves;
  assert.equal(before.results.length, 12);
  assert.equal(after.results.length, 12);
  for (const control of before.results) {
    const measured = after.results.find(row => row.id === control.id && row.trial === control.trial);
    assert.equal(measured.status, 'qualified');
    assert.ok(control.foregroundThroughout && measured.foregroundThroughout);
    assert.deepEqual(measured.snapshot, control.snapshot);
    assert.ok(measured.elapsedMs > 0 && measured.navMs.length > 0);
  }
});

test('all adaptive solves qualify and use the same expanded reference in three foreground trials', () => {
  assert.ok(report.crossOriginIsolated && report.complete);
  assert.equal(report.results.length, 24);
  const changes = {
    'flop-connected': [0, 'bet', 1000],
    'flop-100bb-32': [0, 'bet', 15000],
    'turn-two-tone': [0, 'raise', 5000],
    'river-polarized': [0, 'bet', 15000],
    'river-facing-bet': [0, 'raise', 10000],
  };
  for (const fixture of report.fixtures) {
    const rows = trials(fixture.id);
    assert.deepEqual(rows.map(row => row.trial), [0, 1, 2]);
    for (const row of rows) {
      assert.ok(row.foregroundThroughout);
      for (const stage of [row.baseline, row.baselineAudit, row.adapted, row.adaptedAudit].filter(Boolean)) {
        if (stage.status === 'declined') continue;
        assert.equal(stage.status, 'qualified');
        const snapshot = stage.snapshot ?? stage.expandedSnapshot;
        assert.ok(snapshot.quality.qualified && snapshot.quality.attainedPotFraction <= 0.005);
        assert.equal(snapshot.quality.requestedPotFraction, 0.005);
        assert.ok(stage.elapsedMs > 0);
        assert.ok(stage.runtime.allocatorPeakBytes <= row.options.memoryBudgetBytes);
        if (!stage.score) continue;
        assert.ok(stage.combinedEstimatedPeakBytes <= row.options.memoryBudgetBytes);
        assert.equal(stage.score.expandedStrategyKey, snapshot.strategyKey);
        assert.equal(stage.score.expandedNashConvBb, stage.score.expandedExploitabilityBb * 2);
        const extra = stage.score.addedResponseGainBb.reduce((a, b) => a + b);
        assert.ok(Math.abs(stage.score.expandedNashConvBb - stage.score.restrictedNashConvBb - extra) < 1e-9);
      }
      if (!changes[row.id]) continue;
      const { actor, kind, basisPoints } = row.recommendation.size;
      assert.deepEqual([actor, kind, basisPoints], changes[row.id]);
      assert.equal(row.status, 'measured');
      assert.ok(row.comparison.sameReferenceGame && row.comparison.sameReferenceStrategy);
      assert.equal(row.baselineAudit.score.expandedStrategyKey, row.adaptedAudit.score.expandedStrategyKey);
      assert.ok(row.comparison.improvementBb > 0);
      assert.ok(row.adapted.snapshot.nodes < row.baselineAudit.expandedSnapshot.nodes);
      if (row.id.startsWith('river-')) assert.ok(row.screenedReplay.verified);
    }
  }
});

test('a high predicted gain cannot override worse river trials or a declined audit', () => {
  for (const row of trials('river-broad')) {
    assert.equal(row.status, 'no-recommendation');
    assert.equal(row.recommendation.reason, 'no-improvement');
    assert.equal(row.baselineAudit.riverTrials.length, 4);
    assert.ok(row.riverScreening[0].opportunity.gainBb > 0);
    assert.ok(row.riverScreening.every(trial => trial.comparison.improvementBb < 0));
    assert.equal(row.adapted, undefined);
  }
  for (const row of report.results.filter(row => row.expectedDecline)) {
    assert.equal(row.baseline.status, 'qualified');
    assert.equal(row.status, 'declined');
    assert.match(row.baselineAudit.reason, row.id === 'flop-memory-refusal' ? /memory-budget/ : /No additional legal wagers/);
    assert.equal(row.baselineAudit.score, undefined);
    assert.equal(row.adapted, undefined);
  }
});

test('a second size on the flop and turn reproduces the first revision and closes the measured gap', () => {
  const followup = report.secondAdditions;
  assert.equal(followup.results.length, 6);
  for (const row of followup.results) {
    const parent = trials(row.id.replace(/-second$/, ''))[row.trial];
    assert.ok(row.foregroundThroughout);
    assert.equal(row.status, 'measured');
    assert.deepEqual(row.baseline.snapshot, parent.adapted.snapshot);
    assert.deepEqual(row.baselineAudit.score, parent.adaptedAudit.score);
    assert.deepEqual(row.recommendation.size, { actor: 1, kind: 'bet', basisPoints: 5000 });
    assert.ok(row.comparison.sameReferenceGame && row.comparison.sameReferenceStrategy);
    assert.ok(row.comparison.improvementBb > 0);
    assert.ok(row.adapted.snapshot.quality.qualified && row.adapted.snapshot.quality.attainedPotFraction <= 0.005);
    assert.ok(row.adaptedAudit.score.expandedNashConvBb <= 0.005 * row.adaptedAudit.score.startingPotBb);
    assert.ok(row.adapted.snapshot.nodes < row.adaptedAudit.expandedSnapshot.nodes);
  }
});
