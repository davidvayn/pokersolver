// Serial matched native pilots; no paid compute, deployment or public activation.
import assert from 'node:assert/strict';
import {spawnSync,execFileSync} from 'node:child_process';
import {readFileSync} from 'node:fs';
import {createHash} from 'node:crypto';
import {performance} from 'node:perf_hooks';

const args=process.argv.slice(2),option=name=>{const i=args.indexOf(name);return i<0?undefined:args[i+1];};
const ids=(option('--fixtures')??'river-dry,river-trips,river-king,river-ace').split(',');
const repeats=Number(option('--repeats')??4);
const compact=args.includes('--compact');
assert(Number.isSafeInteger(repeats)&&repeats>=2&&repeats<=30);
assert.equal(process.platform,'darwin','RSS units are explicitly macOS bytes in this pilot');
const binary='postflop-core/target/release/examples/continuation_compare';
const hash=p=>createHash('sha256').update(readFileSync(p)).digest('hex');
const median=v=>{const x=[...v].sort((a,b)=>a-b);return(x[Math.floor((x.length-1)/2)]+x[Math.floor(x.length/2)])/2;};
const report={schema:'matched-exact-continuations-v1',recordedAt:'2026-12-08',baselineCommit:execFileSync('git',['rev-parse','HEAD'],{encoding:'utf8'}).trim(),
  targets:{gadgetTargetFraction:0.0001,fullTargetFraction:0.005,maxUpdates:131072},
  scope:'Native safe-subgame reconstruction from a common qualified exact source. Complete local response menu; not full-game CFR-D training or general flop depth-limited solving.',compactRecipe:compact,
  methodology:{order:'ABBA repeated; reversed starting adapter on alternate fixtures; serial fresh processes, no concurrent builds/tests.',quality:'Identical exact cards, ranges, chip state, all original actions and common counterfactual safety values. Same DCFR(1.5,0,2), exact full-gadget and original-game BR stopping criteria.',time:'Native optimizer includes state construction/training/qualification/frozen result; separate fresh-process wall time and common source preparation. JSON output formatting excluded from optimizer timer.',memory:'Allocator live/peak includes immutable input plus one active child and retained results. Additional optimizer peak reported separately. /usr/bin/time -l supplies whole native process peak RSS in macOS bytes; not browser memory.',limits:'Small explicit all-in river games; neither production 24-case qualification nor a universal 2GB/10-second claim.'},
  provenance:Object.fromEntries(['postflop-core/examples/continuation_compare.rs','postflop-core/examples/support/continuation.rs','postflop-core/examples/support/fixtures.rs','postflop-core/examples/support/recipe.rs','scripts/postflop/compare-continuations.mjs'].map(p=>[p,hash(p)])),cases:[]};
for(let f=0;f<ids.length;f++){
  const prepStart=performance.now();const prepared=spawnSync(binary,[compact?'prepare-compact':'prepare',ids[f]],{encoding:'utf8',maxBuffer:32*1024*1024,timeout:120000});const preparationProcessMs=performance.now()-prepStart;
  assert.equal(prepared.status,0,prepared.stderr);const family=JSON.parse(prepared.stdout);
  const trials=[],seen=new Map();
  const a=f%2?'multi-valued':'reconstruction',b=f%2?'reconstruction':'multi-valued';
  const order=Array.from({length:repeats*2},(_,i)=>[a,b,b,a][i%4]);
  // Odd repeats need a balanced tail too; do not silently favor one adapter.
  if(repeats%2)order.splice(-2,2,a,b);
  for(const method of order){
    const start=performance.now();const r=spawnSync('/usr/bin/time',['-l',binary,compact?'solve-compact':'solve',method],{input:prepared.stdout,encoding:'utf8',maxBuffer:16*1024*1024,timeout:120000});
    const processMs=performance.now()-start;assert.equal(r.status,0,r.stderr);
    const data=JSON.parse(r.stdout),rss=Number(r.stderr.match(/(\d+)\s+maximum resident set size/)?.[1]);assert(rss>0);
    assert.deepEqual(data.targets,report.targets);
    assert.equal(data.gameKey,family.gameKey);assert.equal(data.sourceStrategyKey,family.sourceStrategyKey);
    if(seen.has(method))assert.equal(data.strategyKey,seen.get(method).strategyKey,'reconstruction must remain frozen/deterministic');else seen.set(method,data);
    trials.push({method,processMs,processPeakRssBytes:rss,solveMs:data.solveMs,totalControlledPeakBytes:data.totalControlledPeakBytes,optimizerPeakAdditionalBytes:data.optimizerPeakAdditionalBytes,qualified:data.qualified});
  }
  const arms=Object.fromEntries([a,b].map(method=>{const rows=trials.filter(r=>r.method===method),result=seen.get(method);assert.equal(rows.length,repeats);return[method,{qualified:rows.every(r=>r.qualified),nashConvBb:result.nashConvBb,gadgetNashConvBb:result.gadgetNashConvBb,medianSolveMs:median(rows.map(r=>r.solveMs)),medianProcessMs:median(rows.map(r=>r.processMs)),maxControlledPeakBytes:Math.max(...rows.map(r=>r.totalControlledPeakBytes)),maxAdditionalBytes:Math.max(...rows.map(r=>r.optimizerPeakAdditionalBytes)),maxProcessRssBytes:Math.max(...rows.map(r=>r.processPeakRssBytes)),strategyKey:result.strategyKey,totalUpdates:result.results.reduce((s,r)=>s+r.updates,0),maxChildUpdates:Math.max(...result.results.map(r=>r.updates)),maxChildNashConvBb:Math.max(...result.results.map(r=>r.quality.nashConvBb)),maxChildGadgetNashConvBb:Math.max(...result.results.map(r=>r.quality.gadgetNashConvBb)),maxChildPositiveCfvIncreaseBb:Math.max(...result.results.map(r=>r.quality.positiveCfvIncreaseBb)),failedChildren:result.results.filter(r=>!r.quality.qualified)}];}));
  const children=family.problems??family.children;
  const startingPotBb=compact?(family.game.potBeforeStreet+family.game.streetBets.reduce((s,x)=>s+x,0))/family.game.unitsPerBb:family.problems[0].potBb;
  const row={id:ids[f],gameKey:family.gameKey,sourceStrategyKey:family.sourceStrategyKey,startingPotBb,fullNashTargetBb:startingPotBb*report.targets.fullTargetFraction,gadgetTargetBb:startingPotBb*report.targets.gadgetTargetFraction,sourceNashConvBb:family.sourceNashConvBb,preparationMs:family.preparationMs,preparationPeakBytes:family.preparationPeakBytes,preparationProcessMs,preparedPayloadBytes:Buffer.byteLength(prepared.stdout),publicChildren:children.length,support:children.map(p=>[p.rows??family.game.ranges[0].length,p.cols??family.game.ranges[1].length]),arms,trials};report.cases.push(row);
  console.error(JSON.stringify({id:row.id,arms:Object.fromEntries(Object.entries(arms).map(([id,r])=>[id,{qualified:r.qualified,nash:r.nashConvBb,ms:r.medianSolveMs,additionalBytes:r.maxAdditionalBytes}]))}));
}
// stdout is machine-readable evidence. The caller uses apply_patch to save the
// checked JSON; this script never edits production files or generated policies.
process.stdout.write(JSON.stringify(report,null,2)+'\n');
