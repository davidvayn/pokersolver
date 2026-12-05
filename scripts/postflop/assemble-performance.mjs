// Assemble measured evidence; never convert missing/resource/quality failures to
// timing passes. All inputs are locally generated benchmark JSON, not policies.
import assert from 'node:assert/strict';
import {readFileSync,writeFileSync} from 'node:fs';
import {createHash} from 'node:crypto';
import {execFileSync} from 'node:child_process';
import os from 'node:os';
const [directory,output]=process.argv.slice(2);
if(!directory||!output) throw new Error('Usage: node assemble-performance.mjs INPUT_DIRECTORY OUTPUT_JSON');
const read=name=>JSON.parse(readFileSync(`${directory}/${name}.json`,'utf8'));
const hash=file=>createHash('sha256').update(readFileSync(file)).digest('hex');
const baseline=read('poker-m6-wasm-baseline'),candidate=read('poker-m6-wasm-candidate-final');
assert.deepEqual(candidate.results.map(r=>[r.id,r.iterations,r.strategyKey,r.quality]),baseline.results.map(r=>[r.id,r.iterations,r.strategyKey,r.quality]));
const matrix=read('poker-m6-browser-matrix'),repeated=read('poker-m6-browser-repeats');
assert.equal(matrix.complete,true);assert.equal(repeated.complete,true);
const frozen=matrix.results.filter(r=>r.frozen);
assert.equal(frozen.length,24);assert.equal(new Set(frozen.map(r=>r.id)).size,24);
const median=values=>[...values].sort((a,b)=>a-b)[Math.ceil(values.length/2)-1];
const shortPilots=[...new Set(candidate.results.map(r=>r.id))].map(id=>{
  const old=baseline.results.filter(r=>r.id===id),next=candidate.results.filter(r=>r.id===id);
  const oldMs=median(old.map(r=>r.trainingMs)),nextMs=median(next.map(r=>r.trainingMs));
  return {id,iterations:next[0].iterations,repeats:next.length,baselineMedianTrainingMs:oldMs,candidateMedianTrainingMs:nextMs,reductionFraction:1-nextMs/oldMs,strategyKey:next[0].strategyKey,qualified:next[0].quality.qualified,note:'Fixed short work; not time to a qualified policy',baseline:old,candidate:next};
});
const cases=matrix.results.map(first=>{
  const rows=repeated.results.filter(r=>r.id===first.id);
  const certified=rows.filter(r=>r.status==='qualified');
  for(const row of certified) {
    assert.equal(row.snapshot.gameKey,first.snapshot.gameKey);
    assert.equal(row.snapshot.strategyKey,first.snapshot.strategyKey);
    assert.deepEqual(row.snapshot.quality,first.snapshot.quality);
    assert.ok(row.runtime.allocatorPeakBytes<=matrix.options.memoryBudgetBytes);
  }
  const times=certified.map(r=>r.elapsedMs).sort((a,b)=>a-b);
  const n=rows.length,successes=rows.filter(r=>r.status==='qualified'&&r.elapsedMs<=10000).length;
  const z=1.959963984540054,p=n?successes/n:null,denominator=n?1+z*z/n:1;
  const center=n?(p+z*z/(2*n))/denominator:null;
  const half=n?z*Math.sqrt(p*(1-p)/n+z*z/(4*n*n))/denominator:null;
  return {id:first.id,frozen:first.frozen,pilot:first,repeatCount:n,
    repeatSummary:{qualified:times.length,failures:n-times.length,p50Ms:times.length?times[Math.ceil(.5*times.length)-1]:null,p90Ms:times.length?times[Math.ceil(.9*times.length)-1]:null,maxMs:times.at(-1)??null,within10s:successes,fractionWithin10s:p,wilson95:n?[center-half,center+half]:null,empiricalWorkerGoal:n>=30&&p>=.9&&times.length===n},
    repeats:rows.map(r=>({status:r.status,elapsedMs:r.elapsedMs,runtime:r.runtime,message:r.message})),
    wholeAppTimingQualified:false,
    limitation:first.status==='refused'?'Exact projected layout exceeds explicit 2GB budget; no pruning or repeated OOMs':first.elapsedMs>10000?'Pilot exceeds 10s; no final 30-repeat latency claim':n<30?'Repeated timing not measured':'Worker-only evidence; form/React frame qualification remains separate',
  };
});
const report={schema:'postflop-performance-m6-v1',recordedAt:'2026-12-05',baselineCommit:'87e6d87c7056549cd4f1445eaf04a5421f14b1c1',
  status:'optimization-assessment-complete; full-workload timing/memory goals NOT met',
  host:{cpu:os.cpus()[0].model,logicalCores:os.cpus().length,memoryBytes:os.totalmem(),macOS:execFileSync('sw_vers',['-productVersion'],{encoding:'utf8'}).trim(),browser:matrix.userAgent,node:process.version,referenceThreads:1,power:'AC Power; no thermal/performance warnings recorded; other personal applications remained open'},
  provenance:{benchmarkSha256:hash('data/postflop/benchmark-v1.json'),buildManifestSha256:hash('lib/postflop/pkg/manifest.json'),wasmSha256:hash('lib/postflop/pkg/postflop_core_bg.wasm'),workerSha256:hash('lib/postflop/worker.ts'),viewCacheSha256:hash('lib/postflop/frozen-views.ts')},
  methodology:{options:matrix.options,serialLatencyTrials:true,buildFlavor:'Next development Webpack worker; release Rust/WASM. Production build verified separately, not retimed.',cacheState:'Already-loaded app; warmed HTTP assets; each result uses a newly constructed app Worker/WASM session',measurement:matrix.measurement,coldWorkerAndAssetStartup:'One default app solve checked separately; no 30-repeat cold-browser claim',warmWorkerFreshSolve:'Not the app lifecycle: each new solve deliberately owns a fresh cancellable worker',samplingUncertainty:'Wilson 95% intervals are descriptive; 30 empirical successes do not prove a population percentile',skippedRepeats:'Known resource refusals/slow pilots remain visible rather than repeated solely to inflate counts',boundedPilot:'narrow-open uses 18 exact combos/seat; it is not the broader UI flopExample input'},
  shortPilots,nativePairs:read('poker-m6-native-final'),independentThroughput:{...read('poker-m6-throughput'),variant:'M6 before sharing profile/response qualification; throughput-only diagnostic'},
  notAdopted:{simd128:{kind:'single matched 256-update narrow-open probe before paired qualification',scalarMs:12600.083041,simdMs:12373.071166,strategyKey:'1c267cb3e68ddfd1fe5d2b21f57273ad27df3ba8bb72d0121694822fab777764',reason:'About 1.8% on one case is inconclusive; no broader benefit established; shipped artifact remains scalar'},externalEngine:'No imported engine, external-engine speed claim, dependency or licensing change',browserThreads:'Independent-job throughput is not single-solve speed; no duplicated multi-GB browser sessions or simultaneous traverser updates introduced'},
  browserMemory:read('poker-m6-browser-memory-final'),
  actualDefaultUi:read('poker-m6-ui-default'),browserFunctional:read('poker-m6-ui-functional'),frozenViewCache:read('poker-m6-view-cache'),cases,
};
writeFileSync(output,JSON.stringify(report,null,2)+'\n');
console.log(JSON.stringify({frozenCases:frozen.length,pilotQualityPasses:frozen.filter(r=>r.status==='qualified').length,pilotRefusals:frozen.filter(r=>r.status==='refused').length,workerTimingPasses:cases.filter(r=>r.frozen&&r.repeatSummary.empiricalWorkerGoal).length,wholeWorkloadQualified:false}));
