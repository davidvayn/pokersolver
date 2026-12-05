import { readFileSync, writeFileSync } from 'node:fs';
import { spawn, spawnSync } from 'node:child_process';
import { describe, expect, it } from 'vitest';
import { flopPilot, performanceFixtures } from './performance-fixtures';
import * as wasm from './pkg/postflop_core.js';
import { FrozenViews } from './frozen-views';
import type { RiverSnapshot } from './types';

interface Audit { snapshot: RiverSnapshot; phases: Record<string,number> }
const binary='postflop-core/target/release/river';
const options={targetPotFraction:0.005,memoryBudgetBytes:2_000_000_000};
const pilots=[{id:'narrow-open',iterations:32},{id:'broad-open',iterations:8},{id:'flop-stress-facing-short',iterations:2}];
function input(id:string,iterations:number) {return JSON.stringify({game:flopPilot(id),options,iterations});}
function audit(path:string,id:string,iterations:number): Audit {
  const result=spawnSync(path,[],{input:input(id,iterations),encoding:'utf8',timeout:120000});
  expect(result.status,result.stderr).toBe(0); const reply=JSON.parse(result.stdout); expect(reply.ok).toBe(true); return reply.result;
}
describe.runIf(process.env.POSTFLOP_PERFORMANCE==='1')('M6 matched performance probes, not latency qualification',()=>{
  it.runIf(!!process.env.POSTFLOP_VIEW_CACHE_REPORT)('compares repeated exact continuation reads, not fresh solving',()=>{
    wasm.initSync({module:readFileSync('lib/postflop/pkg/postflop_core_bg.wasm')});
    const s=new wasm.RiverSession(JSON.stringify({game:flopPilot('narrow-open'),options}));
    try {
      s.step(64);s.step(64);s.step(32);const snapshot:RiverSnapshot=JSON.parse(s.check());expect(snapshot.quality.qualified).toBe(true);
      let sourceCalls=0;const cache=new FrozenViews(snapshot.gameKey,snapshot.strategyKey,(key,path)=>{sourceCalls++;return s.view(key,path);},8*1024*1024);
      const expected=cache.read(snapshot.strategyKey,[]),results=[];
      for(let trial=0;trial<5;trial++) {
        const durations:Record<string,number>={};
        for(const arm of trial%2?['cached','uncached']:['uncached','cached']) {
          const start=performance.now();const value=arm==='cached'?cache.read(snapshot.strategyKey,[]):JSON.parse(s.view(snapshot.strategyKey,'[]'));
          durations[arm]=performance.now()-start;expect(value).toEqual(expected);
        }
        results.push({trial,...durations});
      }
      expect(sourceCalls).toBe(1);
      writeFileSync(process.env.POSTFLOP_VIEW_CACHE_REPORT!,JSON.stringify({schema:'postflop-m6-frozen-view-cache-v1',strategyKey:snapshot.strategyKey,sourceCalls,results,note:'WASM/JSON read only; excludes worker transport and UI; cache primed once'},null,2)+'\n');
      console.log(JSON.stringify({repeatedViewReads:results}));
    }finally{s.free();}
  },120000);
  it.runIf(!!process.env.POSTFLOP_WASM_PILOT_REPORT)('measures identical short WASM work, not time-to-qualified-policy',()=>{
    const memory=wasm.initSync({module:readFileSync(process.env.POSTFLOP_WASM_PATH ?? 'lib/postflop/pkg/postflop_core_bg.wasm')}).memory;
    const results=[];
    for(const {id,iterations} of pilots) for(let trial=0;trial<3;trial++) {
      wasm.postflop_reset_allocation_peak(); let start=performance.now();
      const session=new wasm.RiverSession(JSON.stringify({game:flopPilot(id),options}));
      const preparationMs=performance.now()-start;
      try {
        start=performance.now(); session.step(iterations); const trainingMs=performance.now()-start;
        start=performance.now();const snapshot:RiverSnapshot=JSON.parse(session.check());const qualificationMs=performance.now()-start;
        results.push({id,iterations,trial,preparationMs,trainingMs,qualificationMs,strategyKey:snapshot.strategyKey,quality:snapshot.quality,allocatorPeakBytes:JSON.parse(wasm.postflop_allocation_stats()).peakBytes,wasmMemoryBytes:memory.buffer.byteLength});
      } finally {session.free();}
    }
    writeFileSync(process.env.POSTFLOP_WASM_PILOT_REPORT!,JSON.stringify({schema:'postflop-m6-wasm-pilots-v1',threads:1,results},null,2)+'\n');
    console.log(JSON.stringify({wasmShortPilots:results.map(r=>({id:r.id,trial:r.trial,trainingMs:r.trainingMs,qualificationMs:r.qualificationMs}))}));
  },120000);
  it.runIf(!!process.env.POSTFLOP_BASELINE_NATIVE)('pairs exact old/new work and preserves every frozen f64 policy',()=>{
    const results=[];
    for (const {id,iterations} of pilots) for(let trial=0;trial<3;trial++) {
      // AB/BA order limits warmup/thermal ordering bias; no concurrent timing.
      const order=trial%2?['candidate','baseline']:['baseline','candidate'];
      const pair:Record<string,Audit>={};
      for(const arm of order) pair[arm]=audit(arm==='baseline'?process.env.POSTFLOP_BASELINE_NATIVE!:binary,id,iterations);
      expect(pair.candidate.snapshot.strategyKey).toBe(pair.baseline.snapshot.strategyKey);
      expect(pair.candidate.snapshot.quality).toEqual(pair.baseline.snapshot.quality);
      results.push({id,iterations,trial,order,strategyKey:pair.candidate.snapshot.strategyKey,quality:pair.candidate.snapshot.quality,baseline:pair.baseline.phases,candidate:pair.candidate.phases});
    }
    if(process.env.POSTFLOP_PERFORMANCE_REPORT) writeFileSync(process.env.POSTFLOP_PERFORMANCE_REPORT,JSON.stringify({schema:'postflop-m6-native-pairs-v1',threads:1,results},null,2)+'\n');
    console.log(JSON.stringify({matchedPilots:results}));
  },120000);
  it.runIf(!!process.env.POSTFLOP_THROUGHPUT_REPORT)('separates independent two-process throughput from single-job latency',async()=>{
    const cases=[pilots[0],pilots[1]], serialStart=performance.now();
    const serial=cases.map(c=>audit(binary,c.id,c.iterations)), serialMs=performance.now()-serialStart;
    const parallelStart=performance.now();
    const parallel=await Promise.all(cases.map(c=>new Promise<Audit>((resolve,reject)=>{
      const child=spawn(binary,[],{stdio:['pipe','pipe','pipe']}); let stdout='',stderr='';
      child.stdout.on('data',p=>{stdout+=p;});child.stderr.on('data',p=>{stderr+=p;});child.on('error',reject);
      child.on('close',code=>{try{if(code!==0) throw new Error(stderr);const reply=JSON.parse(stdout);if(!reply.ok) throw new Error(JSON.stringify(reply));resolve(reply.result);}catch(e){reject(e);}});
      child.stdin.end(input(c.id,c.iterations));
    })));
    const parallelMs=performance.now()-parallelStart;
    expect(parallel.map(r=>r.snapshot)).toEqual(serial.map(r=>r.snapshot));
    const result={schema:'postflop-m6-independent-throughput-v1',serialMs,parallelMs,jobs:cases,parallelProcesses:2,notSingleSolveAcceleration:true};
    writeFileSync(process.env.POSTFLOP_THROUGHPUT_REPORT!,JSON.stringify(result,null,2)+'\n'); console.log(JSON.stringify(result));
  },120000);
  it.runIf(!!process.env.POSTFLOP_FIXTURES_PATH)('exports the unchanged full workload and explicitly named bounded pilots for browser measurement',()=>{
    const fixtures=performanceFixtures(); expect(fixtures.filter(f=>f.frozen)).toHaveLength(24);
    writeFileSync(process.env.POSTFLOP_FIXTURES_PATH!,JSON.stringify({options,fixtures},null,2)+'\n');
    const manifest=JSON.parse(readFileSync('lib/postflop/pkg/manifest.json','utf8')); expect(manifest.target).toBe('web');
  });
});
