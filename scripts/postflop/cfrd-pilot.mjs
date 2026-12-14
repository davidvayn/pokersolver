// Native source-free experiments only. stdout is evidence, never an activation.
import assert from 'node:assert/strict';
import {spawnSync,execFileSync} from 'node:child_process';
import {readFileSync,statSync} from 'node:fs';
import {createHash} from 'node:crypto';
import {performance} from 'node:perf_hooks';
const args=process.argv.slice(2),opt=(key,fallback)=>{const i=args.indexOf(key);return i<0?fallback:args[i+1];};
assert.equal(process.platform,'darwin','time -l RSS is recorded in macOS bytes');
const spots=opt('--spots','turn-dry,turn-paired,turn-flush').split(',');
const updates=opt('--updates','64,256').split(',').map(Number);
const repeats=Number(opt('--repeats','1')),child=Number(opt('--child-max','2048'));
const solvers=opt('--child-solvers','dcfr').split(',');assert(solvers.length>0&&new Set(solvers).size===solvers.length&&solvers.every(s=>['dcfr','sequence-form'].includes(s)));
assert(Number.isInteger(repeats)&&repeats>0&&repeats<=10);
assert(updates.every(n=>Number.isInteger(n)&&n>0&&n<=8192));
const sources=['postflop-core/examples/cfrd_trunk.rs','postflop-core/examples/support/cfrd.rs','postflop-core/examples/support/sequence.rs','postflop-core/examples/support/sequence_training.rs','postflop-core/examples/support/recovery.rs','postflop-core/examples/support/small_lp.rs','postflop-core/examples/support/wall_budget.rs','scripts/postflop/cfrd-pilot.mjs'];
for(const source of sources.filter(s=>s.endsWith('.rs')))assert(statSync('postflop-core/target/release/examples/cfrd_trunk').mtimeMs>=statSync(source).mtimeMs,'rebuild the native example before measuring changed Rust sources');
const report={schema:'source-free-cfrd-experiments-v1',recordedAt:new Date().toLocaleDateString('en-CA',{timeZone:'America/Los_Angeles'}),baselineCommit:execFileSync('git',['rev-parse','HEAD'],{encoding:'utf8'}).trim(),
  provenance:Object.fromEntries(sources.map(p=>[p,createHash('sha256').update(readFileSync(p)).digest('hex')])),
  scope:'Small exact-support strategic turn/flop games. No source policy is built by the decomposed process. All public arrivals, zero-own-reach rows, and declared betting actions retained. Not a public solver or qualification of the original 24 workloads.',
  methodology:{time:'Serial fresh native processes; solveMs covers construction through whole-game frozen reconstruction/evaluation; processMs additionally includes startup/input preparation/output. Dense stops at its first 16-update checkpoint meeting the same 0.5%-pot target; CFR-D uses a declared fixed trunk budget. No parallel compiles/tests.',memory:'Controlled allocation peak plus /usr/bin/time -l whole-native-process peak RSS, macOS bytes; not browser memory. Frozen recipe excludes regrets and child policies.'},runs:[]};
const games=new Map(),identities=new Map();
for(const spot of spots)for(let repeat=0;repeat<repeats;repeat++){
  const jobs=[['dense'],...updates.flatMap(n=>solvers.map(s=>['decomposed',String(n),String(child),'--child-solver',s]))];
  if(repeat%2)jobs.reverse();
  for(const [method,...settings] of jobs){
    const command=[method,spot,...settings];for(const flag of ['--uniform-trunk','--profile-summaries','--after-river'])if(args.includes(flag)&&method==='decomposed')command.push(flag);
    const started=performance.now();const r=spawnSync('/usr/bin/time',['-l','postflop-core/target/release/examples/cfrd_trunk',...command],{encoding:'utf8',maxBuffer:8*1024*1024,timeout:900000});const processMs=performance.now()-started;
    assert.equal(r.status,0,`${command.join(' ')}: ${r.error??r.stderr}`);
    const data=JSON.parse(r.stdout),rss=Number(r.stderr.match(/(\d+)\s+maximum resident set size/)?.[1]);assert(rss>0);
    const game=data.gameKey??data.snapshot.gameKey,target=data.targetBb??data.snapshot.quality.requestedTargetBb;
    const inputKey=JSON.stringify([game,target]);if(games.has(spot))assert.equal(games.get(spot),inputKey);else games.set(spot,inputKey);
    const configuration=JSON.stringify([method,spot,data.options??null]),identity=data.recipeKey??data.snapshot.strategyKey;
    if(identities.has(configuration))assert.equal(identities.get(configuration),identity,'repeated frozen strategies must be deterministic');else identities.set(configuration,identity);
    const qualityPass=method==='dense'?data.snapshot.quality.qualified:data.qualified&&data.children.limitHits===0&&data.children.worstErrorBb<=data.options.childErrorBb&&data.recovery.gadgetLimitHits===0&&data.recovery.worstGadgetErrorBb<=data.options.recoveryErrorBb&&data.recovery.cfvExcessLimitHits===0&&data.recovery.worstCfvExcessBb<=data.options.recoveryErrorBb&&data.conservationResidualBb<=1e-10;
    const run={repeat,processMs,processPeakRssBytes:rss,...data,qualityPass};report.runs.push(run);
    console.error(JSON.stringify({spot,method,childSolver:run.options?.childSolver??'dcfr',updates:run.options?.trunkUpdates??run.snapshot.iterations,nashConvBb:run.nashConvBb??run.snapshot.quality.nashConvBb,solveMs:run.solveMs,peakRss:rss,qualified:run.qualified??run.snapshot.quality.qualified,qualityPass}));
  }
}
process.stdout.write(JSON.stringify(report,null,2)+'\n');
