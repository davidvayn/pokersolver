import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import { createHash } from 'node:crypto';
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { test } from 'node:test';
import { fileURLToPath } from 'node:url';
import { gunzipSync } from 'node:zlib';
import { assess, compare } from './recovery-study.mjs';

const options = { trunkUpdates:512, childMaxUpdates:2048, recoveryMaxUpdates:2048, recoveryErrorBb:0.0002, childErrorBb:0.002 };
function fixture() {
  const quality = { qualified:true, nashConvBb:0.009, targetBb:0.01, conservationResidualBb:0 };
  const common = { gameKey:'g', recipeKey:'r', method:'sequence', options, quality };
  const train = { ...common, training:{updates:512, childSolves:1, childLimitHits:0,
    worstChildErrorBb:0.002, lpSuccesses:1, lpFallbacks:0, cuts:1} };
  const audit = {combinedPass:true, cutsVerified:1, gadgetsVerified:2, conservationResidualBb:0,
    worstGadgetErrorBb:0.0002,worstCfvExcessBb:0.0002, probabilityResidual:0,
    nashConvBb:0.009,boundaryInputFingerprint:'inputs',privatePolicyRows:100};
  const replay = {...common, audit, recovery:{solves:2,gadgetLimitHits:0,cfvExcessLimitHits:0,
    worstGadgetErrorBb:0.0002,worstCfvExcessBb:0.0002}};
  const dense = {gameKey:'g',snapshot:{quality:{requestedTargetBb:0.01}}};
  return {dense,train,replay};
}
test('passing NashConv alone never certifies recovery, training or completeness', () => {
  const {train,replay}=fixture();
  assert(assess(train,replay).combinedPass);
  for (const change of [
    {audit:undefined}, {audit:{...replay.audit,gadgetsVerified:1}}, {failure:{kind:'numerical'}},
    {audit:{...replay.audit,worstCfvExcessBb:.00020001}},
    {recovery:{...replay.recovery,gadgetLimitHits:1}}, {auditError:'bad coverage'},
    {audit:{...replay.audit,nashConvBb:.0091}},
  ]) {
    const verdict=assess(train,{...replay,...change});
    assert(verdict.nashPass);
    assert.equal(verdict.combinedPass,false);
  }
  train.training.childLimitHits++;
  assert.equal(assess(train,replay).combinedPass,false);
});

test('refuse mismatched game, recipe, boundary or altered gate',()=>{
  const {dense,train,replay}=fixture();
  for (const change of [{gameKey:'other'}, {recipeKey:'other'}, {audit:{...replay.audit,boundaryInputFingerprint:'edited'}}]) {
    assert.throws(()=>compare('test',dense,train,replay,{...replay,...change}));
  }
  assert.throws(()=>assess(train,{...replay,options:{...options,recoveryErrorBb:.001}}));
});

const data = name => readFileSync(new URL('../../data/postflop/' + name, import.meta.url));
const diagnostics = JSON.parse(data('recovery-diagnostics-2026-12-14.json'));
const study = JSON.parse(data('recovery-validation-2026-12-14.json'));
const followup = JSON.parse(data('recovery-followup-2026-12-14.json'));
const reuse = JSON.parse(data('recovery-child-reuse-2026-12-14.json'));
const basis = JSON.parse(data('recovery-basis-reuse-2026-12-14.json'));
const recipes = gunzipSync(data('recovery-recipes-2026-12-14.ndjson.gz')).toString().trimEnd().split('\n');
const historical = JSON.parse(data('sequence-flop-validation-2026-12-12.json'))
  .frozenConfigurationValidation.runs.filter(r => r.method === 'decomposed');

test('reused river solves preserve every frozen strategy, response and safety verdict', () => {
  assert.equal(reuse.schema, 'native-cfrd-child-reuse-v1');
  const expected = [...study.runs, ...followup.runs.slice(1)];
  assert.equal(reuse.runs.length, expected.length);
  for (const [i, row] of reuse.runs.entries()) {
    const baseline = expected[i];
    const audited = followup.replays[i] ?? baseline;
    const { train, checked, sequenceVerdict } = row;
    assert.equal(row.spot, baseline.spot);
    assert.equal(row.frozenSha256, baseline.frozenSha256);
    assert.equal(train.recipeKey, baseline.train.recipeKey);
    assert.equal(train.gameKey, baseline.train.gameKey);
    assert.deepEqual(train.options, baseline.train.options);
    assert.equal(train.method, audited.checked.method);
    assert.equal(checked.method, train.method);
    assert.deepEqual(train.quality, audited.checked.quality);
    assert.deepEqual(checked.quality, train.quality);
    assert.deepEqual(checked.audit, audited.checked.audit);
    assert.deepEqual(sequenceVerdict, assess(train, checked, train.options.trunkUpdates));
    assert.deepEqual(sequenceVerdict, audited.verdict ?? baseline.sequenceVerdict);
    const t = train.training;
    assert(t.reuse && t.reuseChildren);
    assert(t.childHits > 0 && t.childHits <= t.lpSuccesses);
    assert(t.peakRetainedBytes <= 2 * 1024 * 1024);
    assert.equal(t.lpPivots + t.savedPivots, baseline.train.training.lpPivots);
    for (const field of ['childSolves','lpSuccesses','lpFallbacks','childLimitHits','worstChildErrorBb']) {
      assert.equal(t[field], baseline.train.training[field]);
    }
  }
  const { train, withoutChildReuse: control } = reuse.runs[0];
  assert(control.training.reuse && !control.training.reuseChildren);
  assert.equal(control.training.childHits, 0);
  assert.equal(control.recipeKey, train.recipeKey);
  assert.deepEqual(control.quality, train.quality);
  assert.equal(control.training.lpPivots, train.training.lpPivots + train.training.savedPivots);
});

test('phase-I reuse preserves frozen strategies, checks and cold pivot counts', () => {
  assert.equal(basis.schema, 'native-cfrd-basis-reuse-v1');
  assert.equal(basis.runs.length, reuse.runs.length);
  for (const [index, row] of basis.runs.entries()) {
    const reference = reuse.runs[index];
    assert.equal(row.spot, reference.spot);
    assert.equal(row.updates, reference.train.options.trunkUpdates);
    assert.equal(row.frozenSha256, reference.frozenSha256);
    assert.deepEqual([...row.order].sort(), ['cold', 'original', 'warm']);
    for (const variant of row.order) {
      const result = row[variant];
      assert.deepEqual(result.verdict, reference.sequenceVerdict);
      assert.equal(result.strategy, reference.checked.audit.completeStrategyFingerprint);
      assert.equal(result.nashConvBb, reference.checked.quality.nashConvBb);
      const t = result.training;
      assert(t.peakRetainedBytes <= 2 * 1024 * 1024);
      for (const key of ['lpSuccesses', 'lpFallbacks', 'childSolves', 'childHits', 'childLimitHits', 'worstChildErrorBb', 'savedPivots']) {
        assert.equal(t[key], reference.train.training[key]);
      }
      assert.equal(t.lpPivots + (t.basisSavedPivots ?? 0), reference.train.training.lpPivots);
    }
    const {cold, warm} = row;
    assert.equal(cold.training.basisAttempts, 0);
    const t = warm.training;
    assert(t.reuseBasis && t.basisHits > 0 && t.basisSavedPivots > t.basisBuildPivots);
    assert.equal(t.basisAttempts, t.basisHits + t.basisRestarts);
    assert.equal(t.basisAttempts + t.childHits, t.childSolves);
  }
});

test('native high-card replay preserves the measured strategies and verdicts', {
  skip: process.env.POSTFLOP_RECOVERY_REPLAY !== '1',
}, t => {
  const binary = fileURLToPath(new URL('../../postflop-core/target/release/examples/cfrd_recovery', import.meta.url));
  const dir = mkdtempSync(join(tmpdir(), 'cfrd-regression-'));
  t.after(() => rmSync(dir, {recursive:true, force:true}));
  const recipe = join(dir, 'high.json');
  writeFileSync(recipe, recipes[0]);
  const high = study.runs.find(r => r.spot === 'flop-fresh-high');
  for (const [method, reference] of [['sequence', followup.replays[0].checked], ['dcfr', high.legacy]]) {
    const live = JSON.parse(execFileSync(binary, ['replay', high.spot, method, recipe, '--audit']));
    assert.equal(live.method, reference.method);
    assert.deepEqual(live.audit, reference.audit);
    assert.deepEqual(live.quality, reference.quality);
    assert.equal(assess(high.train, live).combinedPass, method === 'sequence');
  }
});

test('the same frozen high-card trunk reproduces both legacy safety failures and the checked repair', () => {
  const high = study.runs.find(r => r.spot === 'flop-fresh-high');
  const { train, uncached, checked, legacy } = high;
  const bytes = recipes[0];
  assert.equal(createHash('sha256').update(bytes).digest('hex'), high.frozenSha256);
  assert.equal(JSON.parse(bytes).key, train.recipeKey);
  assert.equal(train.recipeKey, uncached.recipeKey);
  assert.deepEqual(train.quality, uncached.quality);
  assert.equal(train.training.reuse, true);
  assert.equal(uncached.training.reuse, false);
  for (const field of ['lpSuccesses', 'lpFallbacks', 'lpPivots', 'worstChildErrorBb']) {
    assert.equal(train.training[field], uncached.training[field]);
  }
  const baseline = diagnostics.baseline.runs.find(r => r.method === 'decomposed');
  for (const run of [baseline, diagnostics.firstAttempt, diagnostics.legacyReplay]) {
    assert.equal(run.recipeKey, train.recipeKey);
    assert.equal(run.gameKey, train.gameKey);
    assert.deepEqual(run.options, train.options);
  }
  assert.equal(diagnostics.firstAttempt.failure.kind, 'numerical');
  assert.equal(diagnostics.firstAttempt.quality, undefined);
  assert.deepEqual(legacy.audit, diagnostics.legacyReplay.audit);
  assert.equal(legacy.audit.gadgetLimitHits, 4);
  assert.equal(legacy.audit.cfvHandsAboveLimit, 58);
  assert.equal(high.legacyVerdict.nashPass, true);
  assert.equal(high.legacyVerdict.combinedPass, false);
  assert.equal(checked.audit.gadgetsVerified, 490);
  assert.equal(checked.audit.privatePolicyRows, 104872);
  assert.equal(checked.audit.cfvHandsAboveLimit, 0);
  assert.equal(checked.audit.gadgetLimitHits, 0);
  assert.notEqual(legacy.audit.completeStrategyFingerprint, checked.audit.completeStrategyFingerprint);
  assert.equal(high.sequenceVerdict.combinedPass, true);
  assert(checked.recovery.lp.riverRescaleSuccesses > 0);
  assert(checked.recovery.lp.worstRetryPricingGapBb < 1e-10);
});

test('the master retry fixes the rejected monotone run without changing other recovered rows', () => {
  assert.equal(followup.replays.length, study.runs.length);
  assert.equal(recipes.length, study.runs.length);
  for (const [i, row] of study.runs.entries()) {
    const {spot, checked, verdict, frozenSha256} = followup.replays[i];
    assert.equal(spot, row.spot);
    assert.equal(frozenSha256, row.frozenSha256);
    assert.equal(createHash('sha256').update(recipes[i]).digest('hex'), frozenSha256);
    assert.equal(checked.method, 'take-follow-minimum-slack-sequence-form-v2');
    assert.equal(checked.audit.boundaryInputFingerprint, row.legacy.audit.boundaryInputFingerprint);
    assert.deepEqual(verdict, assess(row.train, checked));
    assert(verdict.recoveryPass && verdict.trainingPass);
    assert.equal(checked.recovery.lp.riverRetryExhausted, 0);
    assert.equal(checked.recovery.lp.successes, 2 * row.train.training.cuts);
    assert.equal(checked.audit.cfvHandsAboveLimit, 0);
    assert.equal(checked.audit.gadgetLimitHits, 0);
    assert.equal(verdict.combinedPass, spot !== 'turn-raise');
    if (spot === 'flop-fresh-monotone') {
      assert.equal(row.train.failure.kind, 'numerical');
      assert.equal(row.sequenceVerdict.combinedPass, false);
      assert(checked.recovery.lp.masterRescaleSuccesses > 0);
      assert.equal(followup.runs[0].frozenSha256, frozenSha256);
      assert.deepEqual(followup.runs[0].checked.audit, checked.audit);
    } else {
      assert.deepEqual(checked.audit, row.checked.audit);
      assert.deepEqual(checked.quality, row.checked.quality);
    }
  }
  assert.deepEqual(followup.runs.map(r => [r.spot, r.train.options.trunkUpdates]),
    [['flop-fresh-monotone',512], ['turn-raise',1024], ['turn-raise',2048]]);
  const raised = study.runs.find(r => r.spot === 'turn-raise');
  for (const verdict of [raised.sequenceVerdict, raised.legacyVerdict]) {
    assert(verdict.trainingPass && verdict.recoveryPass);
    assert(!verdict.nashPass && !verdict.combinedPass);
  }
  for (const {spot,dense,train,checked,legacy,sequenceVerdict,legacyVerdict} of followup.runs) {
    const result = compare(spot,dense,train,checked,legacy,train.options.trunkUpdates);
    assert.deepEqual(sequenceVerdict, result.sequenceVerdict);
    assert.deepEqual(legacyVerdict, result.legacyVerdict);
    assert.equal(train.gameKey, study.runs.find(r => r.spot === spot).train.gameKey);
    assert(sequenceVerdict.combinedPass);
    if (spot === 'turn-raise') {
      assert.deepEqual(train.options, {...raised.train.options, trunkUpdates:train.options.trunkUpdates});
      assert.notEqual(train.recipeKey, raised.train.recipeKey);
    }
  }
});

test('all cases retain their matched controls, gates and original frozen inputs', () => {
  assert.equal(study.schema, 'native-cfrd-recovery-study-v1');
  assert.deepEqual(study.runs.map(r => r.spot), ['flop-fresh-high', 'flop-paired', 'flop-fresh-connected',
    'flop-fresh-monotone', 'flop-unseen', 'turn-weighted', 'turn-raise']);
  for (const old of historical) {
    const { train, legacy, legacyVerdict } = study.runs.find(r => r.spot === old.spot);
    assert.equal(train.recipeKey, old.recipeKey);
    assert.equal(train.gameKey, old.gameKey);
    assert.deepEqual(train.options, old.options);
    assert.equal(legacy.quality.nashConvBb, old.nashConvBb);
    assert.equal(legacyVerdict.combinedPass, old.qualityPass);
  }
  for (const row of study.runs) {
    const { spot, dense, train, checked, legacy } = row;
    const computed = compare(spot, dense, train, checked, legacy);
    assert.deepEqual(computed.sequenceVerdict, row.sequenceVerdict);
    assert.deepEqual(computed.legacyVerdict, row.legacyVerdict);
    assert.equal(checked.method, 'take-follow-minimum-slack-sequence-form-v1');
    assert.equal(legacy.method, 'take-follow-dcfr-v1');
    assert.match(row.frozenSha256, /^[a-f0-9]{64}$/);
    assert.equal(train.training.geometryHits + train.training.geometryMisses, train.training.childSolves);
    assert(train.training.peakRetainedBytes <= 2 * 1024 * 1024);
    assert(checked.recovery.lp.maxColumns <= 24);
    if (row.sequenceVerdict.combinedPass) {
      assert.equal(checked.recovery.lp.successes, 2 * train.training.cuts);
      assert.equal(checked.recovery.lp.riverRetryExhausted, 0);
      assert.equal(checked.audit.cfvHandsAboveLimit, 0);
    }
  }
});
