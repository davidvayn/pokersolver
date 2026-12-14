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

test('first and repeated navigation exclude the view round trips from the solve timer', async () => {
  let now = 0;
  const view = { strategyKey:'s', gameKey:'g', actions:[{id:'check'}] };
  class Worker {
    postMessage(request) {
      const {kind,requestId} = request;
      if(kind==='start'){
        now+=45;
        const quality={qualified:true,requestedPotFraction:0.005,nashConvBb:0,requestedTargetBb:0.05};
        this.onmessage({data:{kind:'complete',view,snapshot:{...view,quality,estimatedPeakBytes:100}}});
      } else {
        assert.equal(request.strategyKey,'s');
        assert.equal(request.path.join('/'),'check');
        now+=requestId===1?60:1;
        this.onmessage({data:{kind:'view',jobId:1,requestId,view:{...view,path:request.path}}});
      }
    }
    terminate(){}
  }
  const context=vm.createContext({Worker,performance:{now:()=>now},navigator:{userAgent:'test',hardwareConcurrency:4},
    crossOriginIsolated:true,setTimeout,clearTimeout});
  vm.runInContext(source,context);
  await vm.runInContext("postflopBrowserBenchmark({workerUrl:'test',fixtures:[{id:'turn',gameKey:'g',game:{}}],options:{targetPotFraction:0.005,memoryBudgetBytes:1000},navigation:true})",context);
  const result=JSON.parse(JSON.stringify(context.postflopBenchmarkReport.results[0]));
  assert.equal(result.status,'qualified');
  assert.equal(result.elapsedMs,45);
  assert.deepEqual(result.navMs,[60,1]);
});

test('menu trials alternate order, run serially and retain misses and both tolerances', async () => {
  let active = false;
  const context = vm.createContext({ navigator: { hardwareConcurrency: 8 }, crossOriginIsolated: true,
    async postflopBrowserBenchmark({ fixtures, options }) {
      assert.equal(active, false);
      active = true;
      await Promise.resolve();
      assert.equal(options.memoryBudgetBytes, 2_000_000_000);
      context.postflopBenchmarkReport = { results: [{ id: fixtures[0].id, status: 'measurement-limit' }] };
      active = false;
    },
  });
  vm.runInContext(readFileSync(new URL('./menu-benchmark.js', import.meta.url), 'utf8'), context);
  const jobs = context.postflopMenuSchedule(['wide', 'raise'], 2);
  await context.postflopMenuBenchmark({ fixtures: [{ id: 'wide' }, { id: 'raise' }], jobs });
  const { complete, results } = context.postflopMenuReport;
  assert.equal(complete, true);
  assert.equal(results.length, 8);
  assert.deepEqual(Array.from(results, r => r.id), ['wide','wide','raise','raise','raise','raise','wide','wide']);
  assert.ok(results.every(r => r.status === 'measurement-limit'));
  for (const id of ['wide', 'raise']) {
    for (const target of [0.02, 0.005]) assert.equal(results.filter(r => r.id === id && r.targetPotFraction === target).length, 2);
  }
});

test('omitted sizes have independent inclusive thresholds, applied only to qualified audited games', async () => {
  const { screenOmittedSizes } = await import('./menu-screen.mjs');
  for (const target of [0.005, 0.02]) {
    const game = gameKey => ({ status: 'qualified', snapshot: { gameKey, quality: { requestedPotFraction: target } } });
    const attack = { status: 'measured', candidateQualified: true, controlQualified: true,
      largerControlRows: { addedNashConvPercentPot: target * 100 },
      checkCall: { addedNashConvPercentPot: target * 100 + 0.00001 } };
    const spot = { id: 'toy', split: 'development', commonControl: game('large'),
      withinMenus: { original: game('large'), raise: game('candidate'), wide: game('large') },
      expandedAttacks: { raise: attack, wide: attack } };
    const report = { schema: 'postflop-betting-menu-audit-v1', targetPotFraction: target, cases: [spot] };
    const [wide, root, raise] = screenOmittedSizes(report);
    assert.equal(raise.largerControlRows, 'within-limit');
    assert.equal(raise.checkCall, 'over-limit');
    assert.equal(root.largerControlRows, 'unverified');
    assert.equal(wide.largerControlRows, 'unchanged');
    attack.controlQualified = false;
    assert.equal(screenOmittedSizes(report)[2].largerControlRows, 'unverified');
    assert.throws(() => screenOmittedSizes({ ...report, targetPotFraction: 0.01 }));
  }
});
