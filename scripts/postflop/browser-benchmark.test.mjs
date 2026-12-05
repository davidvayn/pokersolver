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
  const rows=Array.from({length:30},(_,i)=>({id:'river',status:'qualified',elapsedMs:1000+i*100}));
  const group=summarize(rows).groups[0];
  assert.equal(group.n,30);assert.equal(group.p50Ms,2400);assert.equal(group.p90Ms,3600);
  assert.equal(group.maxMs,3900);assert.equal(group.empiricalWorkerGoal,true);
  assert.ok(group.wilson95[0]<.9);assert.ok(group.wilson95[0]>.88);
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
