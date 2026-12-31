import { afterEach, describe, expect, it, vi } from 'vitest';
import { RiverClient, type RiverUpdate } from './client';
import { applyExpansionBatch, buildAdaptiveGame, buildExpandedGame, expansionShortlist, jointRiverShortlist } from './expansion';
import { testExpandedAudit, testGame, testKey, testOptions, testRuntime, testSnapshot, testStrategyKey, testView } from './test-support';
import type { PostflopGameSpec, RiverResponse, RiverTrial } from './types';
function setup(game = testGame()) {
  const ports: Array<Worker & { postMessage: ReturnType<typeof vi.fn>; terminate: ReturnType<typeof vi.fn> }> = [];
  const client = new RiverClient(() => { const port = { onmessage:null,onerror:null,onmessageerror:null,postMessage:vi.fn(),terminate:vi.fn() } as unknown as (typeof ports)[number];ports.push(port);return port; });
  const events:RiverUpdate[]=[];
  const start=()=>client.start(game,testOptions,e=>events.push(e));
  const send=(value:object,index=ports.length-1)=>ports[index].onmessage?.call(ports[index],{data:{schemaVersion:1,jobId:ports[index].postMessage.mock.calls[0][0].jobId,gameKey:testKey,...value}} as MessageEvent);
  const complete=()=>send({kind:'complete',snapshot:testSnapshot(game),view:testView(game),runtime:testRuntime});
  return {client,events,ports,start,send,complete};
}
function riverAudit(game: PostflopGameSpec, indexes: number[]) {
  const result = testExpandedAudit(game);
  const shortlist = expansionShortlist(game, result.audit.candidates);
  const riverTrials = indexes.map((index): RiverTrial => {
    const { actor, kind, basisPoints } = shortlist[index];
    const size = { actor, kind, basisPoints };
    const revised = buildExpandedGame(game, [size]);
    const snapshot = { ...testSnapshot(revised.game), gameKey: String(index).repeat(64), strategyKey: String(index + 4).repeat(64) };
    const { audit } = testExpandedAudit(revised.game, snapshot);
    return { size, snapshot, audit };
  });
  return { kind: 'audit', requestId: 1, strategyKey: testStrategyKey, ...result, riverTrials };
}
afterEach(()=>vi.useRealTimers());
describe('postflop worker lifecycle and fail-closed decoding',()=>{
  it('accepts the explicitly requested quick tolerance without changing identity checks',()=>{
    const f=setup(), options={...testOptions,targetPotFraction:0.02};
    f.client.start(testGame(),options,e=>f.events.push(e));
    f.send({kind:'complete',snapshot:testSnapshot(testGame(),options),view:testView(),runtime:testRuntime});
    expect(f.events.at(-1)?.kind).toBe('complete');f.client.dispose();
  });
  it('validates intermediate quality without allowing an unqualified strategy to be served', () => {
    const { quality } = testSnapshot();
    const pot = quality.startingPotBb;
    const checkpoint = {
      gameKey: testKey, iterations: 8,
      quality: { ...quality, qualified: false, nashConvBb: 0.2, exploitabilityBb: 0.1,
        attainedPotFraction: 0.2 / pot, responseGainBb: [0.1, 0.1],
        bestResponseValueBb: quality.profileValueBb.map(v => v + 0.1) },
    };
    const progress = { kind: 'progress', iterations: 8, snapshot: checkpoint, runtime: testRuntime };
    const f = setup();
    f.start();
    f.send(progress);
    expect(f.events.at(-1)?.kind).toBe('progress');
    expect(() => f.client.view([])).toThrow();
    f.complete();
    expect(f.events.at(-1)?.kind).toBe('complete');
    for (const patch of [{ gameKey: 'f'.repeat(64) }, { iterations: 7 }, { strategyKey: testKey },
      { quality }, { quality: { ...checkpoint.quality, requestedPotFraction: 0.02 } }]) {
      f.start();
      f.send({ ...progress, snapshot: { ...checkpoint, ...patch } });
      expect(f.events.at(-1)?.kind).toBe('error');
    }
    f.client.dispose();
  });
  it('warns without cancelling or relaxing the requested target',()=>{
    vi.useFakeTimers();const f=setup();f.start();vi.advanceTimersByTime(10001);
    expect(f.events.at(-1)?.kind).toBe('overrun');expect(f.ports[0].terminate).not.toHaveBeenCalled();
    f.complete();expect(f.events.at(-1)?.kind).toBe('complete');vi.advanceTimersByTime(20000);expect(f.events.at(-1)?.kind).toBe('complete');f.client.dispose();
  });
  it('terminates replacement/cancel/dispose and rejects stale jobs',()=>{
    vi.useFakeTimers();const f=setup();f.start();f.start();expect(f.ports[0].terminate).toHaveBeenCalledOnce();
    const count=f.events.length;f.send({kind:'progress'},0);f.send({jobId:9999,kind:'progress'});expect(f.events).toHaveLength(count);
    f.client.cancel();expect(f.ports[1].terminate).toHaveBeenCalledOnce();expect(f.events.at(-1)?.kind).toBe('cancelled');
    f.start();const size=f.events.length;f.client.dispose();vi.advanceTimersByTime(20000);expect(f.events).toHaveLength(size);expect(f.ports[2].terminate).toHaveBeenCalledOnce();
  });
  const broken:Record<string,(m:Extract<RiverResponse,{kind:'complete'}>)=>void>={
    'missing snapshot':m=>{delete (m as Partial<typeof m>).snapshot;},
    'unqualified':m=>{m.snapshot.quality.qualified=false;},
    'looser target':m=>{m.snapshot.quality.requestedPotFraction=0.01;},
    'corrupt quality':m=>{m.snapshot.quality.nashConvBb=Infinity;},
    'wrong game':m=>{m.gameKey='bad';},
    'wrong strategy':m=>{m.view.strategyKey='c'.repeat(64);},
    'wrong root path':m=>{m.view.path=['check'];},
    'missing rows':m=>{m.view.rows=[];},
    'duplicate combo':m=>{m.view.rows.push(m.view.rows[0]);},
    'invalid frequency':m=>{m.view.rows[0].probabilities=[-1];},
    'missing action value':m=>{m.view.rows[0].actionEvBb=[];},
    'nonfinite EV':m=>{m.view.rows[0].policyEvBb=NaN;},
    'wrong board':m=>{m.view.state.board[0]=1;},
    'lost chips':m=>{m.view.state.stacks[0]--;},
    'invalid actor':m=>{m.view.state.toAct=null;},
    'missing runtime':m=>{delete (m as Partial<typeof m>).runtime;},
    'invalid compute lanes':m=>{m.runtime.computeThreads=3 as 4;},
    'invalid residual':m=>{m.snapshot.quality.probabilityResidual=0.1;},
    'over-budget result':m=>{m.snapshot.estimatedPeakBytes=3_000_000_000;},
  };
  it.each(Object.entries(broken))('rejects %s without rendering guessed data',(_,mutate)=>{
    const f=setup();f.start();const m:Extract<RiverResponse,{kind:'complete'}>={schemaVersion:1,kind:'complete',jobId:1,gameKey:testKey,snapshot:testSnapshot(),view:testView(),runtime:{...testRuntime}};mutate(m);
    f.send({...m,jobId:f.ports[0].postMessage.mock.calls[0][0].jobId});expect(f.events.at(-1)?.kind).toBe('error');expect(f.ports[0].terminate).toHaveBeenCalledOnce();f.client.dispose();
  });
  it('pins requested paths and rejects unexpected rewinds unless restoring',()=>{
    const f=setup();expect(()=>f.client.view([])).toThrow();f.start();f.complete();f.client.view(['check']);f.client.view([]);
    const count=f.events.length;f.send({kind:'view',requestId:1,view:testView(testGame(),['check'])});expect(f.events).toHaveLength(count);
    f.send({kind:'view',requestId:2,view:testView()});expect(f.events.at(-1)?.kind).toBe('view');
    f.client.view(['check']);f.send({kind:'view',requestId:3,view:testView()});expect(f.events.at(-1)?.kind).toBe('error');expect(f.ports[0].terminate).toHaveBeenCalledOnce();
    f.start();f.complete();f.client.view(['check','check','card:1'],true);f.send({kind:'view',requestId:1,view:testView(testGame(),['check','check']),review:testView(testGame(),['check'])});expect(f.events.at(-1)?.kind).toBe('view');f.client.dispose();
  });
  it('ignores duplicate completion/progress and keeps recoverable line errors pinned',()=>{
    const f=setup();f.start();f.complete();const count=f.events.length;f.complete();f.send({kind:'progress'});expect(f.events).toHaveLength(count);
    f.client.view(['check']);f.send({kind:'error',requestId:1,message:'action: off tree'});expect(f.ports[0].terminate).not.toHaveBeenCalled();
    f.client.view([]);f.send({kind:'view',requestId:2,view:testView()});expect(f.events.at(-1)?.kind).toBe('view');f.client.dispose();
  });
  it('runs the audit against the pinned strategy and resolves cancellation even if completion was queued', () => {
    const f = setup();
    expect(() => f.client.audit()).toThrow('No qualified');
    f.start();
    f.complete();
    f.client.audit();
    const identity = { requestId: 1, strategyKey: testStrategyKey };
    expect(f.ports[0].postMessage).toHaveBeenLastCalledWith(expect.objectContaining({ kind: 'audit', gameKey: testKey, ...identity }));
    expect(f.ports[0].postMessage.mock.lastCall?.[0]).not.toHaveProperty('adaptive');
    expect(() => f.client.view([])).toThrow('audit is running');
    expect(() => f.client.audit()).toThrow('already running');
    const data = testExpandedAudit();
    const progress = { kind: 'audit-progress', ...identity, expandedGameKey: data.audit.expandedGameKey, iterations: 2, checkpoint: null };
    f.send(progress);
    expect(f.events.at(-1)).toMatchObject(progress);
    expect(f.client.cancelAudit()).toBe(true);
    expect(f.ports[0].postMessage).toHaveBeenLastCalledWith(expect.objectContaining({ kind: 'cancel-audit', ...identity }));
    expect(f.client.cancelAudit()).toBe(false);
    const pending = f.events.length;
    f.send({ ...progress, iterations: 4 });
    expect(f.events).toHaveLength(pending);
    f.send({ kind: 'audit', ...identity, ...data });
    expect(f.events.at(-1)).toMatchObject({ kind: 'audit-unverified', reason: 'Audit cancelled' });
    f.send({ kind: 'audit-unverified', ...identity, reason: 'Audit cancelled' });
    expect(f.events).toHaveLength(pending + 1);
    expect(f.ports[0].terminate).not.toHaveBeenCalled();
    f.client.view([]);
    f.send({ kind: 'view', requestId: 2, view: testView() });
    expect(f.events.at(-1)?.kind).toBe('view');
    f.client.dispose();
  });
  it('sends adaptive mode only on the explicitly opted-in audit request', () => {
    const f = setup(testGame([0, 5, 10]));
    f.start();
    f.complete();
    f.client.audit(true);
    expect(f.ports[0].postMessage).toHaveBeenLastCalledWith(expect.objectContaining({
      kind: 'audit', gameKey: testKey, strategyKey: testStrategyKey, requestId: 1, adaptive: true,
    }));
    expect(f.client.cancelAudit()).toBe(true);
    const cancel = f.ports[0].postMessage.mock.lastCall?.[0];
    expect(cancel).toMatchObject({ kind: 'cancel-audit', gameKey: testKey, strategyKey: testStrategyKey, requestId: 1 });
    expect(cancel).not.toHaveProperty('adaptive');
    f.client.dispose();
  });
  it('pins an adaptive audit to its screened tree and frozen warm-start source', () => {
    const game = testGame([0, 5, 10]);
    game.betting.maxRaises = 0;
    const reference = buildAdaptiveGame(game);
    const { audit, expandedSnapshot, ...data } = testExpandedAudit(game);
    const snapshot = {
      ...expandedSnapshot, algorithm: 'exact-flop-turn-river-dcfr-warm-f32x4-f64-v1',
      warmStart: [testStrategyKey, 0.25] as [string, number],
    };
    const result = {
      kind: 'audit', requestId: 1, strategyKey: testStrategyKey, ...data,
      expandedSnapshot: snapshot, retainedPolicy: { additions: reference.additions, snapshot },
      adaptive: { screenedCandidates: reference.screenedCandidates, legalCandidates: reference.legalCandidates, warmStart: true },
      audit: { ...audit, candidates: reference.actions.map(({ path, actor, actionId, target }) =>
        ({ path, actor, actionId, wagerTargetChips: target, gainBb: 0.1 })) },
    };
    const f = setup(game);
    f.start();
    f.complete();
    f.client.audit(true);
    f.send(result);
    expect(f.events.at(-1)).toMatchObject(result);
    f.client.audit(true);
    f.send({ ...result, requestId: 2, expandedSnapshot: { ...snapshot, warmStart: ['f'.repeat(64), 0.25] } });
    expect(f.events.at(-1)).toMatchObject({ kind: 'error', message: expect.stringContaining('adaptive audit source') });
    expect(f.ports[0].terminate).toHaveBeenCalledOnce();
    f.client.dispose();
  });
  it('preserves navigation after a refused audit and accepts a fresh report from the same worker', () => {
    const f = setup();
    f.start();
    f.complete();
    f.client.audit();
    const refusal = { kind: 'audit-unverified', requestId: 1, strategyKey: testStrategyKey, reason: 'Combined memory budget exceeded' };
    f.send(refusal);
    expect(f.events.at(-1)).toMatchObject(refusal);
    f.client.audit();
    f.send(refusal);
    expect(f.events.at(-1)).toMatchObject(refusal);
    const accepted = { kind: 'audit', requestId: 2, strategyKey: testStrategyKey, ...testExpandedAudit(), riverTrials: [] };
    f.send(accepted);
    expect(f.events.at(-1)).toMatchObject(accepted);
    expect(f.ports[0].terminate).not.toHaveBeenCalled();
    f.client.dispose();
  });
  it('accepts an ordered subset of qualified river trials against the original expanded reference', () => {
    const game = testGame();
    const f = setup(game);
    f.start();
    f.complete();
    f.client.audit();
    const result = riverAudit(game, [0, 2]);
    f.send(result);
    expect(f.events.at(-1)).toMatchObject(result);
    expect(f.ports[0].terminate).not.toHaveBeenCalled();
    f.client.dispose();
  });
  it('accepts a river trial equal to the expanded reference when the audit has no remaining omissions', () => {
    const game = testGame();
    game.stacks = [2500, 2500];
    game.betting.maxRaises = 0;
    game.betting.streets[2].bets[1] = [{ kind: 'pot', basisPoints: 1000 }];
    const f = setup(game);
    f.start();
    f.complete();
    f.client.audit();
    const result = riverAudit(game, []);
    const { actor, kind, basisPoints } = expansionShortlist(game, result.audit.candidates)[0];
    const snapshot = result.expandedSnapshot;
    const { quality } = snapshot;
    result.riverTrials = [{
      size: { actor, kind, basisPoints },
      snapshot,
      audit: {
        ...result.audit, baseGameKey: snapshot.gameKey, baseStrategyKey: snapshot.strategyKey,
        profileValueBb: quality.profileValueBb, restrictedBestResponseValueBb: quality.bestResponseValueBb,
        expandedBestResponseValueBb: quality.bestResponseValueBb, restrictedNashConvBb: quality.nashConvBb,
        expandedNashConvBb: quality.nashConvBb, expandedExploitabilityBb: quality.exploitabilityBb,
        responseGainBb: quality.responseGainBb, addedResponseGainBb: [0, 0], candidates: [],
      },
    }];
    f.send(result);
    expect(f.events.at(-1)).toMatchObject(result);
    f.client.audit();
    result.riverTrials[0].snapshot = { ...snapshot, iterations: snapshot.iterations + 1 };
    f.send({ ...result, requestId: 2 });
    expect(f.events.at(-1)?.kind).toBe('error');
    f.client.dispose();
  });
  it.each([
    ['missing trials', (m: ReturnType<typeof riverAudit>) => { delete (m as Partial<typeof m>).riverTrials; }],
    ['reordered trials', (m: ReturnType<typeof riverAudit>) => { m.riverTrials.reverse(); }],
    ['duplicate shortlist sizes', (m: ReturnType<typeof riverAudit>) => { m.riverTrials[1] = m.riverTrials[0]; }],
    ['unlisted size', (m: ReturnType<typeof riverAudit>) => { m.riverTrials[0].size.basisPoints = 3000; }],
    ['trial game mismatch', (m: ReturnType<typeof riverAudit>) => { m.riverTrials[0].audit.baseGameKey = testKey; }],
    ['expanded reference mismatch', (m: ReturnType<typeof riverAudit>) => { m.riverTrials[0].audit.expandedStrategyKey = 'e'.repeat(64); }],
    ['unqualified trial', (m: ReturnType<typeof riverAudit>) => { m.riverTrials[0].snapshot.quality.qualified = false; }],
    ['wrong trial candidates', (m: ReturnType<typeof riverAudit>) => { m.riverTrials[0].audit.candidates = m.audit.candidates; }],
  ] as const)('rejects river trial payloads with %s', (_, mutate) => {
    const game = testGame();
    const f = setup(game);
    f.start();
    f.complete();
    f.client.audit();
    const result = riverAudit(game, [0, 2]);
    mutate(result);
    f.send(result);
    expect(f.events.at(-1)?.kind).toBe('error');
    expect(f.ports[0].terminate).toHaveBeenCalledOnce();
    f.client.dispose();
  });
  it('requires river trials to be absent for a turn audit', () => {
    const game = testGame([0, 5, 10, 23]);
    const f = setup(game);
    f.start();
    f.complete();
    f.client.audit();
    const result = { kind: 'audit', requestId: 1, strategyKey: testStrategyKey, ...testExpandedAudit(game) };
    f.send(result);
    expect(f.events.at(-1)).toMatchObject(result);
    f.client.audit();
    f.send({ ...result, requestId: 2, riverTrials: [] });
    expect(f.events.at(-1)?.kind).toBe('error');
    f.client.dispose();
  });
  it('validates a retained reference and switches the active view identity without restarting', () => {
    const game = testGame([0, 5, 10, 23]);
    game.potBeforeStreet = 2000;
    game.stacks = [10_000, 10_000];
    game.betting.maxRaises = 0;
    const f = setup(game);
    f.start();
    f.complete();
    f.client.audit();
    const result = testExpandedAudit(game);
    const { game: reference, additions } = buildExpandedGame(game);
    const snapshot = result.expandedSnapshot;
    f.send({ kind: 'audit', requestId: 1, strategyKey: testStrategyKey, ...result,
      retainedPolicy: { additions, snapshot } });
    expect(f.events.at(-1)?.kind).toBe('audit');
    f.client.activatePolicy(reference, snapshot, ['check']);
    expect(f.ports[0].postMessage).toHaveBeenLastCalledWith(expect.objectContaining({ kind: 'activate-policy',
      gameKey: testKey, strategyKey: testStrategyKey, requestId: 2, path: ['check'],
      targetGameKey: snapshot.gameKey, targetStrategyKey: snapshot.strategyKey }));
    const view = { ...testView(reference, ['check']), gameKey: snapshot.gameKey, strategyKey: snapshot.strategyKey };
    f.send({ kind: 'policy-activated', requestId: 2, strategyKey: testStrategyKey, snapshot, view, runtime: testRuntime });
    expect(f.events.at(-1)?.kind).toBe('policy-activated');
    f.client.view(['check']);
    expect(f.ports[0].postMessage).toHaveBeenLastCalledWith(expect.objectContaining({ kind: 'view', strategyKey: snapshot.strategyKey, requestId: 3 }));
    f.send({ kind: 'view', requestId: 3, gameKey: snapshot.gameKey, view });
    expect(f.events.at(-1)?.kind).toBe('view');
    expect(f.ports).toHaveLength(1);
    f.client.dispose();
  });
  it.each([[0.02, 'audit'], [0.05, 'error']] as const)(
    'validates a retained joint river strategy with %sbb of added gain per seat',
    (gain, expectedKind) => {
      const game = testGame();
      game.potBeforeStreet = 20_000;
      game.stacks = [60_000, 60_000];
      game.betting.includeAllIn = true;
      game.betting.maxRaises = 1;
      game.betting.streets[2] = {
        bets: [[{ kind: 'pot', basisPoints: 7500 }], [{ kind: 'pot', basisPoints: 7500 }]],
        raises: [[], []],
      };
      const result = testExpandedAudit(game);
      const [additions] = jointRiverShortlist(game, result.audit.candidates);
      const revised = applyExpansionBatch(game, additions);
      const snapshot = { ...testSnapshot(revised), gameKey: 'e'.repeat(64), strategyKey: 'f'.repeat(64) };
      const { audit } = testExpandedAudit(revised, snapshot);
      audit.expandedBestResponseValueBb = [snapshot.quality.bestResponseValueBb[0] + gain, snapshot.quality.bestResponseValueBb[1] + gain];
      audit.addedResponseGainBb = [gain, gain];
      audit.responseGainBb = [snapshot.quality.responseGainBb[0] + gain, snapshot.quality.responseGainBb[1] + gain];
      audit.expandedNashConvBb = audit.responseGainBb[0] + audit.responseGainBb[1];
      audit.expandedExploitabilityBb = audit.expandedNashConvBb / 2;
      for (const candidate of audit.candidates) candidate.gainBb = gain;
      const f = setup(game);
      f.start();
      f.complete();
      f.client.audit();
      f.send({ kind: 'audit', requestId: 1, strategyKey: testStrategyKey, ...result, riverTrials: [],
        retainedPolicy: { additions, snapshot, audit } });
      expect(f.events.at(-1)?.kind).toBe(expectedKind);
      f.client.dispose();
    },
  );
  it.each([
    ['frozen strategy', (m: ReturnType<typeof testExpandedAudit>) => { m.audit.baseStrategyKey = 'e'.repeat(64); }],
    ['expanded strategy', (m: ReturnType<typeof testExpandedAudit>) => { m.audit.expandedStrategyKey = 'e'.repeat(64); }],
    ['restricted baseline', (m: ReturnType<typeof testExpandedAudit>) => { m.audit.restrictedNashConvBb += 0.01; }],
    ['positive gains', (m: ReturnType<typeof testExpandedAudit>) => { m.audit.addedResponseGainBb[0] = Number.NaN; }],
    ['candidate gain bound', (m: ReturnType<typeof testExpandedAudit>) => { m.audit.candidates[0].gainBb += 0.01; }],
    ['candidate path', (m: ReturnType<typeof testExpandedAudit>) => { m.audit.candidates[0].path = ['call']; }],
    ['candidate uniqueness', (m: ReturnType<typeof testExpandedAudit>) => { m.audit.candidates[1] = m.audit.candidates[0]; }],
    ['combined memory', (m: ReturnType<typeof testExpandedAudit>) => { m.combinedEstimatedPeakBytes = testOptions.memoryBudgetBytes + 1; }],
    ['audit phase timings', (m: ReturnType<typeof testExpandedAudit>) => {
      m.runtime = { ...m.runtime, auditPhases: { preparationMs: 1, trainingMs: 2, qualificationMs: 3, comparisonMs: NaN } };
    }],
  ] as const)('rejects malformed audits with invalid %s', (_, mutate) => {
    const f = setup();
    f.start();
    f.complete();
    f.client.audit();
    const data = testExpandedAudit();
    mutate(data);
    f.send({ kind: 'audit', requestId: 1, strategyKey: testStrategyKey, ...data, riverTrials: [] });
    expect(f.events.at(-1)?.kind).toBe('error');
    expect(f.ports[0].terminate).toHaveBeenCalledOnce();
    f.client.dispose();
  });
  it('fails on decode/crash/postMessage/factory failures and permits a new job',()=>{
    const f=setup();f.start();f.ports[0].onmessageerror?.call(f.ports[0],{} as MessageEvent);expect(f.events.at(-1)?.kind).toBe('error');
    f.start();f.ports[1].onerror?.call(f.ports[1],{preventDefault:vi.fn(),message:'crash'} as unknown as ErrorEvent);expect(f.events.at(-1)?.kind).toBe('error');
    f.start();f.complete();f.ports[2].postMessage.mockImplementation(()=>{throw Error('clone');});f.client.view([]);expect(f.events.at(-1)?.kind).toBe('error');expect(f.ports[2].terminate).toHaveBeenCalledOnce();
    const c=new RiverClient(()=>{throw Error('missing worker');});const events:RiverUpdate[]=[];c.start(testGame(),testOptions,e=>events.push(e));expect(events.at(-1)?.kind).toBe('error');c.dispose();f.client.dispose();
  });
  it('rejects unreadable current messages and backwards progress',()=>{
    for(const bad of [{jobId:undefined},{schemaVersion:9},{kind:'view',requestId:999}]){const f=setup();f.start();f.send(bad);expect(f.events.at(-1)?.kind).toBe('error');f.client.dispose();}
    const f=setup();f.start();f.send({kind:'progress',iterations:8,snapshot:null,runtime:testRuntime});f.send({kind:'progress',iterations:7,snapshot:null,runtime:testRuntime});expect(f.events.at(-1)?.kind).toBe('error');f.client.dispose();
  });
});
