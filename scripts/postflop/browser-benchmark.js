/* Execute through browser-harness Runtime.evaluate in an isolated headless tab.
 * This measures the real app worker transport, NOT form parsing/React rendering.
 * Companion UI checks must measure the app's form-to-usable-frame timer. */
globalThis.postflopBrowserBenchmark = async function ({workerUrl, fixtures, options, repeats = 1, limitMs = 60000, ids, navigation = false}) {
  if(globalThis.postflopBenchmarkReport && !globalThis.postflopBenchmarkReport.complete) throw new Error('A serial benchmark is already running');
  const report = globalThis.postflopBenchmarkReport = {
    schema:'postflop-m6-browser-worker-v1', measurement:'fresh-worker-through-result-delivery; excludes form/React frame',
    userAgent:navigator.userAgent, hardwareConcurrency:navigator.hardwareConcurrency,
    crossOriginIsolated, options, repeats, limitMs, navigation, results:[], pending:null, complete:false,
  };
  for (const fixture of fixtures.filter(f => !ids || ids.includes(f.id))) {
    for(let trial=0;trial<repeats;trial++) {
      report.pending={id:fixture.id,trial};
      const result=await new Promise(resolve=>{
        const start=performance.now(), worker=new Worker(workerUrl);
        let last=null, settled=false;
        const page=typeof document==='undefined'?null:document;
        let foregroundThroughout=page?page.visibilityState==='visible':null;
        const visibility=()=>{if(page.visibilityState!=='visible')foregroundThroughout=false;};
        page?.addEventListener('visibilitychange',visibility);
        const done=detail=>{if(settled)return;settled=true;clearTimeout(timer);page?.removeEventListener('visibilitychange',visibility);worker.terminate();resolve({id:fixture.id,frozen:fixture.frozen,trial,elapsedMs:performance.now()-start,foregroundThroughout,...detail});};
        let timer=setTimeout(()=>done({status:'measurement-limit',last}),limitMs);
        worker.onerror=e=>done({status:'worker-error',message:e.message,last});
        worker.onmessage=({data:m})=>{
          if(m.kind==='progress') {last={iterations:m.iterations,checkedAt:m.snapshot?.iterations??last?.checkedAt,quality:m.snapshot?.quality??last?.quality,runtime:m.runtime};return;}
          if(m.kind==='error') {done({status:/memory-budget|tree-limit/.test(m.message)?'refused':'error',message:m.message,last});return;}
          if(m.kind==='complete') {
            const s=m.snapshot;
            if(!s.quality.qualified || s.quality.requestedPotFraction!==options.targetPotFraction || s.quality.nashConvBb>s.quality.requestedTargetBb || m.view.strategyKey!==s.strategyKey || m.view.gameKey!==s.gameKey || s.estimatedPeakBytes>options.memoryBudgetBytes) {done({status:'invalid-result'});return;}
            if(fixture.gameKey && fixture.gameKey!==s.gameKey) {done({status:'wrong-game'});return;}
            const solved={status:'qualified',snapshot:s,runtime:m.runtime,elapsedMs:performance.now()-start};
            if(!navigation || !m.view.actions.some(a=>a.id==='check')) {done(solved);return;}
            // Stop the solve clock at usable delivery. Measure first and
            // repeat reads independently, without extending the solve limit.
            clearTimeout(timer);
            const navMs=[];
            let mark;
            const read=()=>{
              mark=performance.now();
              worker.postMessage({schemaVersion:1,kind:'view',jobId:1,requestId:navMs.length+1,strategyKey:s.strategyKey,path:['check']});
            };
            timer=setTimeout(()=>done({...solved,status:'navigation-timeout',navMs}),5000);
            worker.onmessage=({data:r})=>{
              const duration=performance.now()-mark;
              if(r.kind!=='view'||r.jobId!==1||r.requestId!==navMs.length+1||r.view?.gameKey!==s.gameKey||
                r.view.strategyKey!==s.strategyKey||r.view.path.length!==1||r.view.path[0]!=='check') {
                done({...solved,status:'invalid-navigation'});return;
              }
              navMs.push(duration);
              if(navMs.length===1)read();
              else done({...solved,navMs});
            };
            read();
          }
        };
        worker.postMessage({schemaVersion:1,kind:'start',jobId:1,game:fixture.game,options});
      });
      report.results.push(result);
      // A refusal is deterministic structural evidence; repeat timing cannot
      // turn it into a quality pass. Keep it visible rather than doing 30 OOMs.
      if(result.status==='refused') break;
    }
  }
  report.pending=null;report.complete=true;
  return {complete:true,results:report.results.length};
};

globalThis.postflopBrowserSummary = function () {
  const report=globalThis.postflopBenchmarkReport;
  if(!report) return null;
  const groups=[];
  for(const id of new Set(report.results.map(r=>r.id))) {
    const rows=report.results.filter(r=>r.id===id), times=rows.filter(r=>r.status==='qualified').map(r=>r.elapsedMs).sort((a,b)=>a-b);
    const count=rows.length, successes=rows.filter(r=>r.status==='qualified' && r.elapsedMs<=10000).length;
    const p=successes/count,z=1.959963984540054,denominator=1+z*z/count;
    const center=(p+z*z/(2*count))/denominator;
    const half=z*Math.sqrt(p*(1-p)/count+z*z/(4*count*count))/denominator;
    groups.push({id,n:count,qualified:times.length,p50Ms:times.length?times[Math.ceil(.5*times.length)-1]:null,
      p90Ms:times.length?times[Math.ceil(.9*times.length)-1]:null,maxMs:times.at(-1)??null,
      failures:count-times.length,within10s:successes,fractionWithin10s:p,wilson95:[center-half,center+half],
      foregroundVerified:rows.every(r=>r.foregroundThroughout===true),
      empiricalWorkerGoal:count>=30 && p>=.9 && times.length===count && rows.every(r=>r.foregroundThroughout===true)});
  }
  return {complete:report.complete,pending:report.pending,groups};
};
