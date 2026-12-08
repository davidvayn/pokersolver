import {readFileSync} from 'node:fs';
import vm from 'node:vm';
import {test} from 'node:test';
import assert from 'node:assert/strict';

const source=readFileSync(new URL('./browser-benchmark.js',import.meta.url),'utf8');
function summarize(results,complete=true) {
  const context=vm.createContext({}); vm.runInContext(source,context);
  context.postflopBenchmarkReport={results,complete,pending:complete?null:{id:'pending',trial:2}};
  return JSON.parse(JSON.stringify(context.postflopBrowserSummary()));
}
test('reports empirical p90, full denominator and uncertainty, not population proof',()=>{
  const rows=Array.from({length:30},(_,i)=>({id:'river',status:'qualified',elapsedMs:1000+i*100,foregroundThroughout:true}));
  const group=summarize(rows).groups[0];
  assert.equal(group.n,30);assert.equal(group.p50Ms,2400);assert.equal(group.p90Ms,3600);
  assert.equal(group.maxMs,3900);assert.equal(group.empiricalWorkerGoal,true);
  assert.ok(group.wilson95[0]<.9);assert.ok(group.wilson95[0]>.88);
  assert.equal(summarize(rows.map(r=>({...r,foregroundThroughout:false}))).groups[0].empiricalWorkerGoal,false);
  assert.equal(summarize(rows.map(({foregroundThroughout,...r})=>r)).groups[0].empiricalWorkerGoal,false);
});
test('quality/resource failures and unmeasured cases cannot become timing passes',()=>{
  const rows=Array.from({length:29},()=>({id:'turn',status:'qualified',elapsedMs:500}));
  rows.push({id:'turn',status:'error',elapsedMs:1});
  const groups=summarize([...rows,{id:'flop',status:'refused',elapsedMs:1}],false);
  assert.equal(groups.complete,false);assert.equal(groups.groups[0].empiricalWorkerGoal,false);
  assert.equal(groups.groups[0].failures,1);assert.equal(groups.groups[1].qualified,0);
  assert.equal(groups.groups[1].fractionWithin10s,0);assert.equal(groups.groups[1].p90Ms,null);
  assert.equal(summarize(rows.slice(0,10)).groups[0].empiricalWorkerGoal,false);
});
test('measurement limits retain the last exact quality and its actual update, not a guessed current grade',async()=>{
  let expire;
  class Worker {
    postMessage(){
      this.onmessage({data:{kind:'progress',iterations:8,snapshot:{iterations:8,quality:{nashConvBb:0.2}},runtime:{elapsedMs:50}}});
      this.onmessage({data:{kind:'progress',iterations:9,snapshot:null,runtime:{elapsedMs:60}}});
    }
    terminate(){}
  }
  const context=vm.createContext({Worker,performance:{now:()=>100},navigator:{userAgent:'test',hardwareConcurrency:4},crossOriginIsolated:true,
    setTimeout:fn=>{expire=fn;return 1;},clearTimeout:()=>{}});
  vm.runInContext(source,context);
  const pending=vm.runInContext("postflopBrowserBenchmark({workerUrl:'test',fixtures:[{id:'turn',frozen:true,game:{}}],options:{},limitMs:10})",context);
  expire();await pending;
  const row=JSON.parse(JSON.stringify(context.postflopBenchmarkReport.results[0]));
  assert.equal(row.status,'measurement-limit');assert.equal(row.last.iterations,9);assert.equal(row.last.checkedAt,8);
  assert.deepEqual(row.last.quality,{nashConvBb:0.2});
});
