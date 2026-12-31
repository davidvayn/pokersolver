import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import { readFileSync } from 'node:fs';
import { test } from 'node:test';
import { fileURLToPath } from 'node:url';
import vm from 'node:vm';

const fixtures = execFileSync(process.execPath, [fileURLToPath(new URL('./expansion-browser-source.mjs', import.meta.url))], { encoding: 'utf8' });
const runner = readFileSync(new URL('./refinement-benchmark.js', import.meta.url), 'utf8');
const runtime = (ms, bytes) => ({ elapsedMs: ms, allocatorPeakBytes: bytes, wasmMemoryBytes: bytes * 2 });
const key = letter => letter.repeat(64);

async function benchmark({ wrongReference = false } = {}) {
  let now = 0;
  let active = false;
  class Worker {
    constructor() {
      assert.equal(active, false);
      active = true;
      now += 2;
    }
    terminate() { active = false; }
    postMessage(request) {
      const { kind, jobId, requestId } = request;
      const send = (ms, reply) => {
        now += ms;
        this.onmessage({ data: { schemaVersion: 1, jobId, requestId, ...reply } });
      };
      if (kind === 'start') {
        const { game, options } = request;
        this.game = game;
        this.flop = game.board.length === 3;
        assert.deepEqual(Array.from(game.ranges, range => range.length), this.flop ? [32, 32] : [440, 482]);
        assert.equal(options.targetPotFraction, 0.005);
        assert.equal(options.memoryBudgetBytes, 2_000_000_000);
        this.pot = (game.potBeforeStreet + game.streetBets[0] + game.streetBets[1]) / game.unitsPerBb;
        const snapshot = (g, s) => ({ gameKey: key(g), strategyKey: key(s), iterations: 8, estimatedPeakBytes: 2000,
          quality: { qualified: true, startingPotBb: this.pot, requestedPotFraction: 0.005,
            requestedTargetBb: this.pot * 0.005, nashConvBb: this.pot * 0.003 } });
        this.base = snapshot('a', 'b');
        this.reference = snapshot('c', 'd');
        this.target = this.flop ? this.reference : snapshot('e', 'f');
        this.view = (snapshot, path) => {
          const phase = path.length === 2 ? this.flop ? 'chance' : 'showdown' : 'decision';
          return { gameKey: snapshot.gameKey, strategyKey: snapshot.strategyKey, path, state: { phase },
            actions: phase === 'decision' ? [{ id: 'check' }] : [], chanceCards: phase === 'chance' ? [{ card: 31 }] : [], rows: [] };
        };
        send(10, { kind: 'complete', gameKey: this.base.gameKey, snapshot: this.base, view: this.view(this.base, []), runtime: runtime(9, 1000) });
      } else if (kind === 'audit') {
        assert.equal(requestId, 1);
        assert.equal(request.gameKey, this.base.gameKey);
        assert.equal(request.strategyKey, this.base.strategyKey);
        const audited = (snapshot, fraction) => ({ baseGameKey: snapshot.gameKey, baseStrategyKey: snapshot.strategyKey,
          expandedGameKey: this.reference.gameKey, expandedStrategyKey: this.reference.strategyKey,
          startingPotBb: this.pot, restrictedNashConvBb: snapshot.quality.nashConvBb, expandedNashConvBb: this.pot * fraction });
        const retainedPolicy = { additions: [{ actor: 0, kind: 'bet', basisPoints: 15000 }], snapshot: this.target };
        if (!this.flop) {
          retainedPolicy.audit = audited(this.target, 0.004);
          if (wrongReference) retainedPolicy.audit.expandedStrategyKey = key('0');
        }
        send(20, { ...request, expandedSnapshot: this.reference, audit: audited(this.base, 0.016),
          retainedPolicy, combinedEstimatedPeakBytes: 5000, runtime: runtime(19, 3000) });
      } else if (kind === 'activate-policy') {
        assert.equal(requestId, 2);
        assert.equal(request.gameKey, this.base.gameKey);
        assert.equal(request.strategyKey, this.base.strategyKey);
        assert.equal(request.targetGameKey, this.target.gameKey);
        assert.equal(request.targetStrategyKey, this.target.strategyKey);
        send(3, { ...request, kind: 'policy-activated', snapshot: this.target,
          view: this.view(this.target, request.path), runtime: runtime(2, 2500) });
      } else {
        assert.equal(kind, 'view');
        assert.equal(request.strategyKey, this.target.strategyKey);
        assert.ok(requestId >= 3);
        send(1, { kind: 'view', gameKey: this.target.gameKey, view: this.view(this.target, request.path) });
      }
    }
  }
  const context = vm.createContext({
    Worker, setTimeout, clearTimeout, navigator: { userAgent: 'test', hardwareConcurrency: 4 }, crossOriginIsolated: true,
    performance: { now: () => now }, document: { visibilityState: 'visible', addEventListener() {}, removeEventListener() {} },
  });
  vm.runInContext(`${fixtures}\n${runner}`, context);
  await context.postflopRefinementBenchmark({ workerUrl: 'compiled-worker', cacheState: 'isolated cold-browser pilot' });
  assert.equal(active, false);
  return context.postflopRefinementReport;
}

test('measures fresh worker through qualified activation and then navigates the retained policy', async () => {
  const report = await benchmark();
  assert.equal(report.cacheState, 'isolated cold-browser pilot');
  const [flop, river] = report.results;
  assert.equal(flop.id, 'flop-100bb-32');
  assert.equal(river.id, 'river-broad');
  for (const row of [flop, river]) {
    assert.equal(row.status, 'measured');
    assert.equal(row.baseline.elapsedMs, 12);
    assert.equal(row.audit.elapsedMs, 20);
    assert.equal(row.apply.elapsedMs, 3);
    assert.equal(row.endToEndMs, 35);
    assert.equal(row.referenceMatch.game, true);
    assert.equal(row.referenceMatch.strategy, true);
    assert.equal(row.quality.referenceTargetMet, true);
    assert.equal(row.memory.allocatorPeakBytes, 3000);
    assert.equal(row.memory.wasmMemoryBytes, 6000);
    assert.ok(row.navigation.every(view => view.elapsedMs === 1 && view.view.strategyKey === row.apply.snapshot.strategyKey));
  }
  assert.equal(flop.quality.refinedNashConvBb, flop.quality.refinedExpandedNashConvBb);
  assert.ok(river.quality.refinedNashConvBb < river.quality.refinedExpandedNashConvBb);
  assert.deepEqual(Array.from(flop.navigation, view => view.label), ['first-check', 'repeat-check', 'check-check', 'first-next-street', 'repeat-next-street']);
  assert.deepEqual(Array.from(river.navigation, view => view.label), ['first-check', 'repeat-check', 'check-check']);
});

test('never activates a compact policy scored against a different reference strategy', async () => {
  const { results: [, river] } = await benchmark({ wrongReference: true });
  assert.equal(river.status, 'reference-mismatch');
  assert.equal(river.referenceMatch.game, true);
  assert.equal(river.referenceMatch.strategy, false);
  assert.equal(river.apply, undefined);
  assert.equal(river.endToEndMs, undefined);
});
