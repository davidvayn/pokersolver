import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';
import { test } from 'node:test';
import vm from 'node:vm';
const runner = execFileSync(process.execPath, [fileURLToPath(new URL('./expansion-browser-source.mjs', import.meta.url))], { encoding: 'utf8' });

function benchmarkContext(globals = {}) {
  const context = vm.createContext({ ...globals });
  vm.runInContext(runner, context);
  return context;
}

test('fixed inputs retain broad support, distinct small, overbet and raise targets, and a cap decline', () => {
  const context = benchmarkContext();
  const fixtures = new Map(context.postflopExpansionFixtures().map(row => [row.id, row]));
  const { buildExpandedGame } = context.postflopExpansionHelpers;
  assert.ok(fixtures.get('river-broad').game.ranges.every(range => range.length >= 256));
  assert.ok(fixtures.get('flop-connected').game.ranges.every(range => range.length >= 8));
  const deep = fixtures.get('flop-100bb-32').game;
  assert.ok(deep.ranges.every(range => range.length === 32));
  assert.ok(buildExpandedGame(deep).actions.every(a => a.kind === 'bet' && a.basisPoints === 15_000));
  const { game } = fixtures.get('turn-two-tone');
  const expanded = buildExpandedGame(game);
  const facing = buildExpandedGame(fixtures.get('river-facing-bet').game);
  assert.deepEqual(Array.from(facing.actions, action => [action.kind, action.target]), [['raise', 20000], ['raise', 35000]]);
  assert.ok(expanded.actions.some(action => action.kind === 'bet' && action.target === 1000));
  assert.ok(expanded.actions.some(action => action.kind === 'bet' && action.target === 30000));
  assert.ok(expanded.actions.some(action => action.kind === 'raise' && action.target === 40000 && action.path.join('/') === 'wager:15000'));
  for (const row of fixtures.values()) {
    const reference = buildExpandedGame(row.game);
    for (const action of reference.actions) {
      const adapted = buildExpandedGame(row.game, [action]).game;
      assert.deepEqual(buildExpandedGame(adapted).game, reference.game, row.id);
    }
  }
  assert.equal(buildExpandedGame(fixtures.get('river-stack-capped').game).actions.length, 0);
  assert.equal(fixtures.get('flop-memory-refusal').memoryBudgetBytes, 128 * 1024 * 1024);
});

test('records the regressing top estimate and verifies the selected river trial against its fresh replay', async () => {
  let active = false;
  let starts = 0;
  let now = 0;
  const quality = {
    qualified: true, requestedPotFraction: 0.005, requestedTargetBb: 0.1, nashConvBb: 0.05, startingPotBb: 20,
  };
  const snapshot = (gameKey, strategyKey) => ({ gameKey, strategyKey, quality, estimatedPeakBytes: 100 });
  const checked = (base, reference, expandedNashConvBb, candidates = []) => ({
    baseGameKey: base.gameKey, baseStrategyKey: base.strategyKey,
    expandedGameKey: reference.gameKey, expandedStrategyKey: reference.strategyKey,
    startingPotBb: 20, expandedNashConvBb, restrictedNashConvBb: quality.nashConvBb, candidates,
  });
  const candidate = (wagerTargetChips, gainBb) => ({
    actor: 0, path: [], wagerTargetChips, actionId: `wager:${wagerTargetChips}`, gainBb,
  });
  const size = basisPoints => ({ actor: 0, kind: 'bet', basisPoints });
  class Worker {
    constructor() {
      assert.equal(active, false);
      active = true;
      this.run = Math.floor(starts / 2);
      this.adapted = starts % 2 === 1;
      starts++;
      this.base = this.adapted ? snapshot('selected-game', this.run === 2 ? 'different-strategy' : 'selected-strategy')
        : snapshot('baseline-game', 'baseline-strategy');
    }
    postMessage(request) {
      const identity = { schemaVersion: 1, jobId: request.jobId };
      const send = data => this.onmessage({ data: { ...identity, ...data } });
      if (request.kind === 'start') {
        const sizes = request.game.betting.streets[2].bets[0].map(size => size.basisPoints);
        assert.deepEqual(Array.from(sizes), this.adapted ? [5000, 7500] : [7500]);
        now += 8;
        send({ kind: 'complete', gameKey: this.base.gameKey, snapshot: this.base, view: this.base });
        return;
      }
      assert.equal(request.gameKey, this.base.gameKey);
      assert.equal(request.strategyKey, this.base.strategyKey);
      now += 13;
      const reference = snapshot('reference-game', this.adapted && this.run === 1 ? 'different-reference-strategy' : 'reference-strategy');
      const rejected = snapshot('rejected-game', 'rejected-strategy');
      const selected = snapshot('selected-game', 'selected-strategy');
      send({ ...request, expandedSnapshot: reference, combinedEstimatedPeakBytes: 300,
        audit: this.adapted ? checked(this.base, reference, this.run === 3 ? 0.45 : 0.4) :
          checked(this.base, reference, 0.8, [candidate(30000, 0.5), candidate(10000, 0.4)]),
        riverTrials: this.adapted || this.run === 4 ? [] : [
          { size: size(15000), snapshot: rejected, audit: checked(rejected, reference, 1) },
          { size: size(5000), snapshot: selected, audit: checked(selected, reference, 0.4) },
        ],
      });
    }
    terminate() { active = false; }
  }
  const context = benchmarkContext({
    Worker, setTimeout, clearTimeout, navigator: { userAgent: 'test', hardwareConcurrency: 4 }, crossOriginIsolated: true,
    performance: { now: () => now }, document: { visibilityState: 'visible', addEventListener() {}, removeEventListener() {} },
  });
  await context.postflopExpansionBenchmark({ workerUrl: 'compiled-worker', ids: ['river-broad'], repeats: 5 });
  const [matched, referenceMismatch, strategyMismatch, scoreMismatch, noTrials] = context.postflopExpansionReport.results;
  assert.equal(starts, 9);
  assert.equal(active, false);
  assert.equal(matched.status, 'measured');
  assert.equal(matched.baseline.elapsedMs, 8);
  assert.equal(matched.baselineAudit.elapsedMs, 13);
  assert.equal(matched.baselineAudit.riverTrials.length, 2);
  assert.equal(matched.riverScreening[0].opportunity.basisPoints, 15000);
  assert.equal(matched.riverScreening[0].comparison.afterNashConvBb, 1);
  assert.ok(matched.riverScreening[0].comparison.improvementBb < 0);
  assert.equal(matched.recommendation.size.basisPoints, 5000);
  assert.equal(matched.screenedReplay.verified, true);
  assert.equal(matched.comparison.improvementBb, 0.4);
  assert.equal(referenceMismatch.status, 'reference-mismatch');
  assert.equal(referenceMismatch.comparison.improvementBb, null);
  assert.equal(strategyMismatch.status, 'screened-replay-mismatch');
  assert.equal(strategyMismatch.screenedReplay.sameStrategy, false);
  assert.equal(strategyMismatch.comparison.improvementBb, null);
  assert.equal(scoreMismatch.status, 'screened-replay-mismatch');
  assert.equal(scoreMismatch.screenedReplay.sameExpandedNashConv, false);
  assert.equal(scoreMismatch.comparison.improvementBb, null);
  assert.equal(noTrials.status, 'no-recommendation');
  assert.equal(noTrials.baselineAudit.riverTrials.length, 0);
  assert.equal(noTrials.adapted, undefined);
});
