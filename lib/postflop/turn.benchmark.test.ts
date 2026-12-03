import { readFileSync } from 'node:fs';
import { spawnSync } from 'node:child_process';
import { beforeAll, describe, expect, it } from 'vitest';
import * as wasm from './pkg/postflop_core.js';
import { benchmarkGame } from './fixtures';
import benchmark from '@/data/postflop/benchmark-v1.json';
import type { CoreReply, RiverSnapshot, RiverView } from './types';

describe.runIf(process.env.POSTFLOP_TURN_BENCHMARK === '1')('joint turn/river qualification pilots (not p90)', () => {
  let memory: WebAssembly.Memory;
  beforeAll(() => { memory = wasm.initSync({ module: readFileSync('lib/postflop/pkg/postflop_core_bg.wasm') }).memory; });
  it('reports the unchanged prespecified tree projections before wider qualification', () => {
    for (const { id } of benchmark.cases.filter(c => c.id.startsWith('turn-'))) {
      const reply: CoreReply = JSON.parse(wasm.postflop_request(JSON.stringify({ schemaVersion: 1, op: 'inspect', game: benchmarkGame(id) })));
      expect(reply.ok).toBe(true);
      if (reply.ok) console.log(JSON.stringify({ case: id, structuralProjectionOnly: true, ...reply.result.memory }));
    }
  });
  // These bounded fixtures are explicit smaller games, NOT silently reduced
  // versions of the prespecified latency suite. Full legal private support stays.
  function qualify(id: string, bounded: boolean) {
    const game = benchmarkGame(id);
    if (bounded && id !== 'turn-stress-facing-short') {
      game.betting.maxRaises = 1;
      for (const grid of game.betting.streets) grid.bets = [[{ kind: 'pot', basisPoints: 7500 }], [{ kind: 'pot', basisPoints: 7500 }]];
    }
    const start = performance.now(); wasm.postflop_reset_allocation_peak();
    const session = new wasm.RiverSession(JSON.stringify({ game, options: { targetPotFraction: 0.005, memoryBudgetBytes: 2_000_000_000 } }));
    try {
      let steps = 0, snapshot: RiverSnapshot | null = null;
      for (const checkpoint of [8,32,64,128,256,512,1024,2048,4096]) {
        while (steps < checkpoint) { const count = Math.min(64, checkpoint - steps); session.step(count); steps += count; }
        snapshot = JSON.parse(session.check());
        console.log(JSON.stringify({ case: id, checkpoint: steps, nashConvBb: snapshot!.quality.nashConvBb, elapsedMs: performance.now() - start }));
        if (snapshot!.quality.qualified) break;
      }
      expect(snapshot!.quality.qualified, JSON.stringify(snapshot)).toBe(true);
      const view: RiverView = JSON.parse(session.view(snapshot!.strategyKey, '[]'));
      expect(view.rows).toHaveLength(game.ranges[game.toAct].length);
      const elapsedMs = performance.now() - start;
      const native = spawnSync('postflop-core/target/release/river', [], { input: JSON.stringify({ game, iterations: steps, options: { targetPotFraction: 0.005, memoryBudgetBytes: 2_000_000_000 } }), encoding: 'utf8', timeout: 300_000 });
      expect(native.status, native.stderr).toBe(0);
      const reply = JSON.parse(native.stdout); expect(reply.ok).toBe(true); expect(reply.result.snapshot).toEqual(snapshot);
      console.log(JSON.stringify({ case: id, bounded, snapshot, elapsedMs, allocatorPeakBytes: JSON.parse(wasm.postflop_allocation_stats()).peakBytes, wasmMemoryBytes: memory.buffer.byteLength }));
    } finally { session.free(); }
  }
  it.each(['turn-rainbow', 'turn-connected', 'turn-stress-facing-short'])('qualifies explicit bounded %s with native/WASM parity', id => qualify(id, true), 600_000);
  it.runIf(process.env.POSTFLOP_TURN_WIDE === '1').each(['turn-rainbow', 'turn-two-tone', 'turn-paired', 'turn-connected', 'turn-trips'])('qualifies unchanged prespecified %s with native/WASM parity', id => qualify(id, false), 600_000);
  it('refuses the unchanged deep/full stress tree before allocating oversized tables', () => {
    wasm.postflop_reset_allocation_peak();
    expect(() => new wasm.RiverSession(JSON.stringify({ game: benchmarkGame('turn-stress-deep-full'), options: { targetPotFraction: 0.005, memoryBudgetBytes: 2_000_000_000 } }))).toThrow(/memory-budget/);
    expect(JSON.parse(wasm.postflop_allocation_stats()).peakBytes).toBeLessThan(16_777_216);
  });
});
