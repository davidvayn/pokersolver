// Native-only. Each measurement uses a fresh process and the same declared game.
// A replay is evidence about recovery only. Never charge it as a complete solve.
import assert from 'node:assert/strict';
import { execFileSync, spawnSync } from 'node:child_process';
import { createHash } from 'node:crypto';
import { mkdtempSync, readFileSync, rmSync, statSync, writeFileSync, renameSync } from 'node:fs';
import { join } from 'node:path';
import { cpus, tmpdir } from 'node:os';
import { pathToFileURL } from 'node:url';
import { gunzipSync } from 'node:zlib';

const binary = 'postflop-core/target/release/examples/cfrd_recovery';
const sha = path => createHash('sha256').update(readFileSync(path)).digest('hex');
const cases = ['flop-fresh-high','flop-paired','flop-fresh-connected','flop-fresh-monotone',
  'flop-unseen','turn-weighted','turn-raise'];
const sources = [
  'postflop-core/examples/cfrd_recovery.rs',
  ...['cfrd','recovery','recovery_audit','sequence','sequence_training','small_lp'].map(f => 'postflop-core/examples/support/'+f+'.rs'),
  'scripts/postflop/recovery-study.mjs','postflop-core/Cargo.lock','data/postflop/reference-v1.json',
];
function measure(...args) {
  return measureBinary(binary, ...args);
}
export function measureBinary(executable, ...args) {
  const start = performance.now();
  const proc = spawnSync('/usr/bin/time',['-l',executable,...args],{encoding:'utf8',timeout:900_000,maxBuffer:8*1024*1024});
  const processMs = performance.now() - start;
  const processPeakRssBytes = Number(proc.stderr?.match(/(\d+)\s+maximum resident set size/)?.[1]);
  assert.equal(proc.status,0, String(proc.error ?? proc.stderr));
  assert(processPeakRssBytes > 0);
  return {processMs,processPeakRssBytes,...JSON.parse(proc.stdout)};
}
export function assess(train, audited, updates = 512) {
  const t = train.training, a = audited.audit, r = audited.recovery;
  assert.equal(train.recipeKey, audited.recipeKey);
  assert.equal(train.gameKey, audited.gameKey);
  assert.deepEqual(train.options, audited.options);
  const opts = train.options;
  assert.equal(opts.trunkUpdates,updates);
  assert.equal(opts.recoveryMaxUpdates,2048);
  assert.equal(opts.childMaxUpdates,2048);
  assert.equal(opts.recoveryErrorBb,0.0002);
  assert.equal(opts.childErrorBb,0.002);
  const trained = t.updates === updates && t.childSolves > 0 && t.childLimitHits === 0 &&
    t.worstChildErrorBb <= opts.childErrorBb && t.lpSuccesses + t.lpFallbacks === t.childSolves;
  const q = audited.quality;
  const nash = q?.qualified === true && q.targetBb === 0.01 && q.nashConvBb <= 0.01 && q.nashConvBb >= -1e-10;
  const reconstruction = r.solves === 2*t.cuts && t.cuts>0 && r.gadgetLimitHits === 0 &&
    r.cfvExcessLimitHits === 0 && r.worstGadgetErrorBb <= opts.recoveryErrorBb &&
    r.worstCfvExcessBb <= opts.recoveryErrorBb;
  const verified = a?.combinedPass === true && a.cutsVerified === t.cuts && a.gadgetsVerified === 2*t.cuts &&
    a.conservationResidualBb <= 1e-10 && a.worstGadgetErrorBb <= opts.recoveryErrorBb &&
    a.worstCfvExcessBb <= opts.recoveryErrorBb && a.probabilityResidual <= 1e-10 &&
    Math.abs(a.nashConvBb - q?.nashConvBb) <= 1e-10;
  return {trainingPass:trained,nashPass:nash,recoveryPass:reconstruction,independentPass:verified,
    combinedPass:Boolean(trained && nash && reconstruction && verified && !audited.failure && !audited.auditError &&
      q.conservationResidualBb <= 1e-10)};
}

export function compare(spot, dense, train, checked, legacy, updates = 512) {
  assert(updates === 512 || (spot === 'turn-raise' && [1024,2048].includes(updates)));
  assert.equal(dense.gameKey,train.gameKey);
  assert.equal(dense.snapshot.quality.requestedTargetBb, 0.01);
  assert.equal(checked.method,train.method);
  assert.deepEqual(checked.quality,train.quality,'audit must preserve the exact reconstructed solution');
  const sequenceVerdict = assess(train, checked, updates);
  const legacyVerdict = assess(train, legacy, updates);
  if (legacy.audit && checked.audit) {
    assert.equal(legacy.audit.boundaryInputFingerprint,checked.audit.boundaryInputFingerprint);
    assert.equal(legacy.audit.privatePolicyRows,checked.audit.privatePolicyRows);
  }
  return {spot, sequenceVerdict, legacyVerdict, dense, train, checked, legacy};
}

// Rotate the order to spread startup and thermal effects across variants.
// Compare each result to the original independent audit before reporting speed.
function basisStudy(output, report, original) {
  const reference = 'data/postflop/recovery-child-reuse-2026-12-14.json';
  report.schema = 'native-cfrd-basis-reuse-v1';
  report.sources[reference] = sha(reference);
  report.originalBinarySha256 = sha(original);
  report.cpu = cpus()[0].model;
  report.methodology = 'Serial fresh processes with exact child reuse. Original release, updated cold solver and updated solver with phase-I basis reuse. Each train process includes recovery. Audit replay is separate. RSS is macOS time -l in bytes.';
  const dir = mkdtempSync(join(tmpdir(), 'basis-study-'));
  try {
    const order = ['original', 'cold', 'warm'];
    for (const control of JSON.parse(readFileSync(reference)).runs) {
      const {spot, frozenSha256} = control;
      const updates = control.train.options.trunkUpdates;
      const extra = updates === 512 ? [] : ['--raise-updates=' + updates];
      const row = {spot, updates, order:[...order], frozenSha256};
      for (const variant of order) {
        const path = join(dir, variant + '.json');
        const exe = variant === 'original' ? original : binary;
        const flags = variant === 'cold' ? ['--no-basis-reuse'] : [];
        const train = measureBinary(exe, 'train', spot, 'sequence', path, ...extra, ...flags);
        assert.equal(sha(path), frozenSha256);
        const checked = measureBinary(exe, 'replay', spot, 'sequence', path, '--audit', ...extra);
        assert.equal(train.gameKey, control.train.gameKey);
        assert.deepEqual(train.options, control.train.options);
        assert.deepEqual(train.quality, checked.quality);
        assert.deepEqual(checked.audit, control.checked.audit);
        assert.deepEqual(checked.quality, control.checked.quality);
        const verdict = assess(train, checked, updates);
        assert.deepEqual(verdict, control.sequenceVerdict);
        const t = train.training;
        assert(t.reuse && t.reuseChildren && t.peakRetainedBytes <= 2 * 1024 * 1024);
        if (variant !== 'original') {
          assert.equal(t.reuseBasis, variant === 'warm');
          assert.equal(t.basisAttempts, t.basisHits + t.basisRestarts);
          assert.equal(t.basisHits > 0, t.reuseBasis);
        }
        for (const key of ['lpSuccesses','lpFallbacks','childSolves','childLimitHits','worstChildErrorBb']) {
          assert.equal(t[key], control.train.training[key]);
        }
        // Cache layouts can differ from the archived control. Cold and warm
        // modes of this same build must still hit the same exact children.
        if (variant !== 'original') {
          const other = row[variant === 'warm' ? 'cold' : 'warm']?.training;
          if (other) {
            assert.equal(t.childHits, other.childHits);
            assert.equal(t.savedPivots, other.savedPivots);
          }
        }
        assert.equal(t.lpPivots + t.savedPivots + (t.basisSavedPivots ?? 0),
          control.train.training.lpPivots + control.train.training.savedPivots);
        row[variant] = {
          processMs:train.processMs, processPeakRssBytes:train.processPeakRssBytes,
          controlledPeakBytes:train.controlledPeakBytes, training:t, verdict,
          nashConvBb:checked.quality.nashConvBb, strategy:checked.audit.completeStrategyFingerprint,
        };
        console.error(spot, updates, variant, train.processMs.toFixed(0), t.simplexMs.toFixed(0),
          t.basisHits ?? 0, t.basisRestarts ?? 0, verdict.combinedPass);
      }
      order.push(order.shift());
      report.runs.push(row);
      writeFileSync(output+'.part',JSON.stringify(report,null,2)+'\n');
      renameSync(output+'.part',output);
    }
  } finally {
    rmSync(dir, {recursive:true, force:true});
  }
}

function main() {
  assert.equal(process.platform,'darwin','uses macOS time -l resident set size in bytes');
  const [output, ...spots] = process.argv.slice(2);
  const followup = spots.length === 1 && spots[0] === '--followup';
  const reuse = spots.length === 1 && spots[0] === '--child-reuse';
  const basis = spots.length === 2 && spots[0] === '--basis';
  assert(output && (basis || reuse || followup || spots.every(s => cases.includes(s))),'recovery-study.mjs OUTPUT.json [--basis ORIGINAL_BINARY | --child-reuse | --followup | spot ...]');
  for (const src of sources.filter(p => p.endsWith('.rs'))) {
    assert(statSync(binary).mtimeMs >= statSync(src).mtimeMs,'rebuild before measuring '+src);
  }
  const report = {
    schema:'native-cfrd-recovery-study-v1',date:'2026-12-14',
    base:execFileSync('git',['rev-parse','HEAD'],{encoding:'utf8'}).trim(),
    binarySha256:sha(binary),sources:Object.fromEntries(sources.map(f => [f,sha(f)])),
    methodology:'Serial fresh native processes on macOS. Dense checks every 16 updates. Train includes all declared trunk updates and recovery, excluding recipe file write from solveMs. Replays restore a frozen recipe without training. Process time includes I/O and startup. Allocator requests are separate from peak process RSS.',
    runs:[],
  };
  if (basis) return basisStudy(output, report, spots[1]);
  const dir=mkdtempSync(join(tmpdir(),'cfrd-study-'));
  const plan = (spots.length && !reuse ? spots : cases).map(spot => [spot,512]);
  if (reuse) {
    report.schema = 'native-cfrd-child-reuse-v1';
    report.methodology = 'Serial fresh native processes. All training runs include recovery. Independent audits run separately. The high-card control disables only child result reuse. Compare against the pinned v2 replay for every spot and both raised-turn follow-ups.';
    for (const name of ['validation','followup']) {
      const file = 'data/postflop/recovery-'+name+'-2026-12-14.json';
      report.sources[file] = sha(file);
    }
    plan.push(['turn-raise',1024], ['turn-raise',2048]);
  }
  if (followup) {
    const prior = 'data/postflop/recovery-validation-2026-12-14.json';
    const bundle = 'data/postflop/recovery-recipes-2026-12-14.ndjson.gz';
    report.sources[prior] = sha(prior);
    report.sources[bundle] = sha(bundle);
    const recipes = gunzipSync(readFileSync(bundle)).toString().trimEnd().split('\n');
    const original = JSON.parse(readFileSync(prior)).runs;
    assert.deepEqual(original.map(r => r.spot), cases);
    assert.equal(recipes.length, original.length);
    report.replays = original.map(({spot,train,legacy,frozenSha256}, i) => {
      const path = join(dir,spot+'.frozen');
      writeFileSync(path, recipes[i]);
      assert.equal(sha(path), frozenSha256);
      const checked = measure('replay',spot,'sequence',path,'--audit');
      const verdict = assess(train,checked);
      if (checked.audit) assert.equal(checked.audit.boundaryInputFingerprint, legacy.audit.boundaryInputFingerprint);
      return {spot, frozenSha256, checked, verdict};
    });
    plan.splice(0,1,['flop-fresh-monotone',512],['turn-raise',1024],['turn-raise',2048]);
  }
  for (const [spot,updates] of plan) {
    const extra = updates === 512 ? [] : ['--raise-updates='+updates];
    const path=join(dir,spot+'.json');
    const train=measure('train',spot,'sequence',path,...extra,'--no-basis-reuse');
    const checked=measure('replay',spot,'sequence',path,'--audit',...extra);
    const row = reuse
      ? {spot, train, checked, sequenceVerdict:assess(train,checked,updates)}
      : compare(spot,measure('dense',spot),train,checked,measure('replay',spot,'dcfr',path,'--audit',...extra),updates);
    if (spot === 'flop-fresh-high') {
      const uncached=measure('train',spot,'sequence',path+'.uncached','--no-basis-reuse',reuse ? '--no-child-reuse' : '--uncached');
      assert.equal(uncached.recipeKey,train.recipeKey);
      assert.deepEqual(uncached.quality,train.quality);
      assert(readFileSync(path).equals(readFileSync(path+'.uncached')));
      if (reuse) row.withoutChildReuse=uncached;
      else row.uncached=uncached;
    }
    row.frozenSha256=sha(path);
    report.runs.push(row);
    writeFileSync(output+'.part',JSON.stringify(report,null,2)+'\n');
    renameSync(output+'.part',output);
    console.error(spot,train.recipeKey,train.quality?.nashConvBb,row.sequenceVerdict.combinedPass,train.failure??checked.auditError??'');
  }
}

if (process.argv[1] && pathToFileURL(process.argv[1]).href === import.meta.url) main();
