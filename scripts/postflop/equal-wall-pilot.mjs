// Equal ALLOWANCES, never padded timings or quality-selected checkpoints.
import assert from 'node:assert/strict';
import {spawnSync,execFileSync} from 'node:child_process';
import {readFileSync,statSync} from 'node:fs';
import {createHash} from 'node:crypto';
import {performance} from 'node:perf_hooks';
const args=process.argv.slice(2),opt=(key,fallback)=>{const i=args.indexOf(key);return i<0?fallback:args[i+1];};
assert.equal(process.platform,'darwin','time -l RSS uses macOS bytes');
const spots=opt('--spots','flop-dry,flop-paired').split(',');
const budgets=opt('--budgets-ms','30000').split(',').map(Number),reserve=Number(opt('--reserve-ms','8000')),repeats=Number(opt('--repeats','1'));
assert(budgets.every(n=>Number.isSafeInteger(n)&&n>0&&n<=300000));
assert(Number.isSafeInteger(reserve)&&reserve>=0&&budgets.every(n=>reserve<=n));
assert(Number.isSafeInteger(repeats)&&repeats>0&&repeats<=4);
const binary='postflop-core/target/release/examples/cfrd_trunk';
const sources=['postflop-core/examples/cfrd_trunk.rs','postflop-core/examples/support/cfrd.rs','postflop-core/examples/support/sequence.rs','postflop-core/examples/support/sequence_training.rs','postflop-core/examples/support/recovery.rs','postflop-core/examples/support/small_lp.rs','postflop-core/examples/support/wall_budget.rs','scripts/postflop/equal-wall-pilot.mjs'];
for(const p of sources.filter(p=>p.endsWith('.rs')))assert(statSync(binary).mtimeMs>=statSync(p).mtimeMs,'rebuild the native example before measuring');
const report={schema:'equal-wall-cfrd-pilot-v1',recordedAt:'2026-12-11',baselineCommit:execFileSync('git',['rev-parse','HEAD'],{encoding:'utf8'}).trim(),
  provenance:Object.fromEntries(sources.map(p=>[p,createHash('sha256').update(readFileSync(p)).digest('hex')])),
  protocol:{budgetsMs:budgets,commonValidationReserveMs:reserve,repeats,initialization:'Fresh serial processes, empty regrets; no compiling/tests during measurements.',stopping:'Admit complete trunk updates until the common wall allowance minus fixed validation reserve minus longest-observed next update +10%. No intermediate NashConv checks or best-checkpoint selection. Never pad unused time.',time:'Native entry/input preparation through freeze/JSON round-trip/reconstruction/full quality check. processMs additionally includes process startup, JSON output and exit. Both must fit to count as within budget.',overruns:'Whole updates and validation are not preempted. Every overrun or no-strategy result stays visible and cannot count as within-budget success.',quality:'Unchanged 0.5%-pot NashConv, child 0.002bb and reconstruction 0.0002bb gates/caps; all cards/actions/support and f64 arithmetic retained.',memory:'Controlled allocator peak and /usr/bin/time -l native process RSS in macOS bytes, not browser RAM.',scope:'Same two-holding/seat, 2bb-pot/stack exact-game flop fixtures; not the original 24-workload or browser qualification.'},runs:[]};
const inputs=new Map(),identities=new Map();
for(let b=0;b<budgets.length;b++)for(let s=0;s<spots.length;s++)for(let repeat=0;repeat<repeats;repeat++) {
  const order=(b+s+repeat)%2?['sequence-form','dcfr']:['dcfr','sequence-form'];
  for(const solver of order){
    const command=['wall',spots[s],String(budgets[b]),String(reserve),'--child-solver',solver];
    const started=performance.now();const r=spawnSync('/usr/bin/time',['-l',binary,...command],{encoding:'utf8',maxBuffer:8*1024*1024,timeout:budgets[b]+120000});const processMs=performance.now()-started;
    if(r.status!==0){report.runs.push({spot:spots[s],solver,requestedMs:budgets[b],repeat,processMs,error:String(r.error??r.stderr),exitCode:r.status,acceptedWithinBudget:false});console.error(JSON.stringify(report.runs.at(-1)));continue;}
    const d=JSON.parse(r.stdout),rss=Number(r.stderr.match(/(\d+)\s+maximum resident set size/)?.[1]);assert(rss>0);
    assert.equal(d.wallBudget.requestedMs,budgets[b]);assert.equal(d.wallBudget.validationReserveMs,reserve);assert.equal(d.options.childErrorBb,0.002);assert.equal(d.options.recoveryErrorBb,0.0002);assert.equal(d.options.recoveryMaxUpdates,2048);assert.equal(d.targetBb,0.01);
    const settings={...d.options};delete settings.childSolver;delete settings.trunkUpdates;
    const input=JSON.stringify([d.gameKey,d.targetBb,settings]);if(inputs.has(spots[s]))assert.equal(inputs.get(spots[s]),input);else inputs.set(spots[s],input);
    if(d.noStrategy){assert.equal(d.options.trunkUpdates,0);assert.equal(d.recipeKey,null);assert.equal(d.nashConvBb,null);assert.equal(d.qualified,false);}
    else{const key=JSON.stringify([spots[s],solver,d.options.trunkUpdates]);if(identities.has(key))assert.equal(identities.get(key),d.recipeKey);else identities.set(key,d.recipeKey);}
    const qualityPass=!d.noStrategy&&d.qualified&&d.children.limitHits===0&&d.recovery.gadgetLimitHits===0&&d.recovery.cfvExcessLimitHits===0&&d.conservationResidualBb<=1e-10;
    const budgetMet=d.wallBudget.nativeBudgetMet&&processMs<=budgets[b];
    const row={repeat,solver,processMs,processPeakRssBytes:rss,...d,qualityPass,budgetMet,acceptedWithinBudget:qualityPass&&budgetMet,processOverrunMs:Math.max(0,processMs-budgets[b]),utilization:processMs/budgets[b]};report.runs.push(row);
    console.error(JSON.stringify({spot:row.spot,solver,budgetMs:budgets[b],updates:row.options.trunkUpdates,nash:row.nashConvBb,processMs,budgetMet,qualityPass,accepted:row.acceptedWithinBudget}));
  }
}
process.stdout.write(JSON.stringify(report,null,2)+'\n');
