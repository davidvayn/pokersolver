import { readFileSync } from 'node:fs';
import { spawnSync } from 'node:child_process';
import { beforeAll, describe, expect, it } from 'vitest';
import * as wasm from './pkg/postflop_core.js';
import { benchmarkGame } from './fixtures';
import benchmark from '@/data/postflop/benchmark-v1.json';
import type { CoreReply, PostflopGameSpec, RiverSnapshot, RiverView } from './types';

function gameFor(id: string): PostflopGameSpec {
  if (id === 'flop-stress-facing-short') return benchmarkGame(id);
  const game = benchmarkGame(id === 'narrow-open' ? 'flop-rainbow' : 'flop-two-tone');
  game.potBeforeStreet = 10000; game.stacks = [10000,10000];
  game.ranges = [game.ranges[0],game.ranges[0]];
  game.betting.maxRaises = 1;
  for (const grid of game.betting.streets) { grid.bets = [[{kind:'pot',basisPoints:5000}],[{kind:'pot',basisPoints:5000}]]; grid.raises = [[{kind:'pot',basisPoints:10000}],[{kind:'pot',basisPoints:10000}]]; }
  return game;
}

describe.runIf(process.env.POSTFLOP_FLOP_BENCHMARK === '1')('complete flop qualification pilots, not p90 qualification', () => {
  let memory: WebAssembly.Memory;
  beforeAll(() => { memory = wasm.initSync({module:readFileSync('lib/postflop/pkg/postflop_core_bg.wasm')}).memory; });
  it('keeps the unchanged full prespecified flop matrix visible, including refusals', () => {
    for (const {id} of benchmark.cases.filter(c => c.id.startsWith('flop-'))) {
      const game = benchmarkGame(id), reply: CoreReply = JSON.parse(wasm.postflop_request(JSON.stringify({schemaVersion:1,op:'inspect',game})));
      expect(reply.ok).toBe(true);
      let refusal: string | null = null;
      // The short-facing full-support case is solved below; the rest are only
      // preflighted. Refusals must happen before large allocation, not pruning.
      if (id !== 'flop-stress-facing-short') {
        wasm.postflop_reset_allocation_peak();
        try { const s = new wasm.RiverSession(JSON.stringify({game,options:{targetPotFraction:0.005,memoryBudgetBytes:2_000_000_000}})); s.free(); }
        catch (e) { refusal = String(e); }
        if (refusal) expect(refusal).toMatch(/memory-budget|tree-limit/);
      }
      console.log(JSON.stringify({case:id,preflightOnly:true,structuralProjection:reply.ok?reply.result.memory.estimatedPeakBytes:null,refusal}));
    }
  });
  it.each(['narrow-open','broad-open','flop-stress-facing-short'])('qualifies %s without hidden leaves/range pruning', id => {
    const game = gameFor(id), options = {targetPotFraction:0.005,memoryBudgetBytes:2_000_000_000};
    wasm.postflop_reset_allocation_peak(); const start = performance.now();
    const session = new wasm.RiverSession(JSON.stringify({game,options}));
    const phases = {preparationMs:performance.now()-start,trainingMs:0,qualificationMs:0,firstViewMs:0};
    try {
      let steps = 0, snapshot: RiverSnapshot | null = null;
      for (const checkpoint of [8,32,64,128,256,512,1024]) {
        let mark = performance.now();
        while (steps < checkpoint) { const n=Math.min(64,checkpoint-steps); session.step(n); steps+=n; }
        phases.trainingMs += performance.now()-mark; mark=performance.now(); snapshot=JSON.parse(session.check()); phases.qualificationMs+=performance.now()-mark;
        console.log(JSON.stringify({case:id,checkpoint:steps,nashConvBb:snapshot!.quality.nashConvBb,elapsedMs:performance.now()-start}));
        if (snapshot!.quality.qualified) break;
      }
      expect(snapshot!.quality.qualified,JSON.stringify(snapshot)).toBe(true);
      let mark=performance.now(); const view:RiverView=JSON.parse(session.view(snapshot!.strategyKey,'[]')); phases.firstViewMs=performance.now()-mark;
      expect(view.rows).toHaveLength(game.ranges[game.toAct].length);
      const elapsedMs=performance.now()-start, peak=JSON.parse(wasm.postflop_allocation_stats()).peakBytes;
      expect(peak).toBeLessThan(options.memoryBudgetBytes); expect(peak).toBeLessThan(snapshot!.estimatedPeakBytes);
      const native=spawnSync('postflop-core/target/release/river',[],{input:JSON.stringify({game,options,iterations:steps}),encoding:'utf8',timeout:600_000});
      expect(native.status,native.stderr).toBe(0); const reply=JSON.parse(native.stdout); expect(reply.ok).toBe(true); expect(reply.result.snapshot).toEqual(snapshot);
      console.log(JSON.stringify({case:id,bounded:id!=='flop-stress-facing-short',rangeSupport:game.ranges.map(r=>r.length),snapshot,phases,nativePhases:reply.result.phases,elapsedMs,allocatorPeakBytes:peak,wasmMemoryBytes:memory.buffer.byteLength}));
    } finally { session.free(); }
  }, 900_000);
  it.runIf(process.platform==='darwin' && process.env.POSTFLOP_FLOP_RSS==='1')('measures native RSS separately from allocator and WASM memory',()=>{
    const game=gameFor('flop-stress-facing-short');
    const result=spawnSync('/usr/bin/time',['-l','postflop-core/target/release/river'],{input:JSON.stringify({game,iterations:8,options:{targetPotFraction:0.005,memoryBudgetBytes:2_000_000_000}}),encoding:'utf8',timeout:120_000});
    expect(result.status,result.stderr).toBe(0);const reply=JSON.parse(result.stdout);expect(reply.ok).toBe(true);expect(reply.result.snapshot.quality.qualified).toBe(true);
    // Darwin getrusage(2) documents ru_maxrss in bytes, unlike Linux.
    const nativePeakRssBytes=Number(/(\d+)\s+maximum resident set size/.exec(result.stderr)?.[1]);expect(nativePeakRssBytes).toBeGreaterThan(0);expect(nativePeakRssBytes).toBeLessThan(2_000_000_000);
    console.log(JSON.stringify({case:'flop-stress-facing-short',nativePeakRssBytes,strategyKey:reply.result.snapshot.strategyKey,phases:reply.result.phases}));
  },120_000);
});
