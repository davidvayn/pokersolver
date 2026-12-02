import { readFileSync } from 'node:fs';
import { spawnSync } from 'node:child_process';
import { beforeAll, describe, expect, it } from 'vitest';
import * as wasm from './pkg/postflop_core.js';
import { benchmarkGame } from './fixtures';
import benchmark from '@/data/postflop/benchmark-v1.json';
import type { RiverSnapshot, RiverView } from './types';

describe.runIf(process.env.POSTFLOP_RIVER_BENCHMARK === '1')('prespecified river workload: single fresh-result pilot, not p90 qualification', () => {
  let memory: WebAssembly.Memory;
  beforeAll(() => { memory = wasm.initSync({ module: readFileSync('lib/postflop/pkg/postflop_core_bg.wasm') }).memory; });
  it.each(benchmark.cases.filter(c => c.id.startsWith('river-')))('qualifies $id without range/action pruning', ({ id }) => {
    const start = performance.now(); wasm.postflop_reset_allocation_peak();
    const game = benchmarkGame(id), session = new wasm.RiverSession(JSON.stringify({ game }));
    let snapshot: RiverSnapshot | null = null;
    try {
      let steps = 0;
      for (const checkpoint of [8, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192]) {
        while (steps < checkpoint) { const count = Math.min(64, checkpoint - steps); session.step(count); steps += count; }
        snapshot = JSON.parse(session.check());
        if (snapshot!.quality.qualified) break;
      }
      expect(snapshot!.quality.qualified, JSON.stringify(snapshot)).toBe(true);
      const view: RiverView = JSON.parse(session.view(snapshot!.strategyKey, '[]'));
      expect(view.rows).toHaveLength(game.ranges[game.toAct].length);
      const elapsedMs = performance.now() - start;
      const native = spawnSync('postflop-core/target/release/river', [], { input: JSON.stringify({ game, iterations: steps }), encoding: 'utf8', timeout: 120_000 });
      expect(native.status, native.stderr).toBe(0);
      const reply = JSON.parse(native.stdout); expect(reply.ok).toBe(true);
      expect(reply.result.snapshot).toEqual(snapshot);
      console.log(JSON.stringify({ case: id, iterations: snapshot!.iterations, nashConvBb: snapshot!.quality.nashConvBb,
        targetBb: snapshot!.quality.requestedTargetBb, elapsedMs,
        allocatorPeakBytes: JSON.parse(wasm.postflop_allocation_stats()).peakBytes,
        wasmMemoryBytes: memory.buffer.byteLength, estimatedPeakBytes: snapshot!.estimatedPeakBytes,
        gameKey: snapshot!.gameKey, strategyKey: snapshot!.strategyKey, nodes: snapshot!.nodes, cells: snapshot!.comboActionCells }));
    } finally { session.free(); }
  }, 180_000);
});
