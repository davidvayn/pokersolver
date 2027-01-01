import { describe, expect, it, vi } from 'vitest';
import { PostflopStudy, studyFlopInitialization, studySolvePending, usesExpandedChartTree } from './session';
import type { RiverUpdate } from './client';
import { applyExpansionBatch, buildAdaptiveGame, buildExpandedGame, expansionShortlist } from './expansion';
import { buildDeepSetup } from './deep-setup';
import { applyBettingMenu } from './menus';
import { fastFlopExample, riverGame } from './study';
import { testExpandedAudit, testKey, testRuntime, testSnapshot, testStrategyKey, testView } from './test-support';
import type { PostflopGameSpec, RiverView } from './types';
function setup(now: () => number = () => 100) {
  const transport={start:vi.fn(),live:vi.fn(),endLive:vi.fn(),view:vi.fn(),audit:vi.fn(),activatePolicy:vi.fn(),cancelAudit:vi.fn(() => true),cancel:vi.fn(),dispose:vi.fn()};
  const study=new PostflopStudy(transport,now);
  const game=()=>transport.start.mock.calls.at(-1)![0] as PostflopGameSpec;
  const emit=(event:RiverUpdate,index=transport.start.mock.calls.length-1)=>transport.start.mock.calls[index][2](event);
  const complete=()=>emit({schemaVersion:1,kind:'complete',jobId:1,gameKey:testKey,snapshot:testSnapshot(game()),view:testView(game()),runtime:testRuntime});
  const view=(path:string[],review?:RiverView)=>emit({schemaVersion:1,kind:'view',jobId:1,gameKey:testKey,requestId:1,view:testView(game(),path),review});
  return {study,transport,game,emit,complete,view,state:study.getSnapshot};
}
describe('general study session interface',()=>{
  it.each(['learned', 'conditioned'] as const)('uses the %s start for the imported expanded game until a manual edit', initialization => {
    const f = setup();
    const spot = buildDeepSetup({ depth: 100, line: 'single', board: 'Ac Jd 7h', expanded: true });
    expect(f.study.loadDeepSpot(spot, 0, initialization)).toBe(true);
    f.study.edit({}, 'flop', { targetPotFraction: 0.001 });
    expect(studyFlopInitialization(f.state())).toBe(initialization);
    f.study.solve();
    expect(f.game()).toEqual(spot.game);
    expect(f.transport.start.mock.calls[0][3]).toBe(initialization);
    f.study.cancel();
    f.study.edit({ flopIpRaise: '' });
    expect(studyFlopInitialization(f.state())).toBeUndefined();
    f.study.solve();
    expect(f.transport.start.mock.calls[1][3]).toBeUndefined();
  });
  it('uses ordinary dispatch for compact charts and edited ranges or menus', () => {
    const f = setup();
    const input = { depth: 100, line: 'single', board: 'Ac Jd 7h' } as const;
    expect(f.study.loadDeepSpot(buildDeepSetup(input), 0, 'conditioned')).toBe(true);
    expect(studyFlopInitialization(f.state())).toBeUndefined();

    expect(f.study.loadDeepSpot(buildDeepSetup({ ...input, expanded: true }), 0, 'conditioned')).toBe(true);
    f.study.setMenu('wide');
    expect(studyFlopInitialization(f.state())).toBeUndefined();
    f.study.setMenu('original');
    expect(studyFlopInitialization(f.state())).toBe('conditioned');
    f.study.edit({ ipRange: 'KK' });
    expect(studyFlopInitialization(f.state())).toBeUndefined();
    f.study.solve();
    expect(f.transport.start.mock.calls[0][3]).toBeUndefined();
  });
  it('submits the exact selected menu and keeps the accuracy target independent',()=>{
    const f=setup();
    const draft=fastFlopExample();
    const original=riverGame(draft);
    expect(f.state().menu).toBe('original');
    f.study.edit(draft,'flop',{targetPotFraction:0.005});
    f.study.solve();expect(f.game()).toEqual(original);
    f.study.setMenu('raise');
    expect(f.state().phase).toBe('dirty');
    expect(f.state().options.targetPotFraction).toBe(0.005);
    f.complete();expect(f.state().snapshot).toBeNull();
    f.study.solve();expect(f.game()).toEqual(applyBettingMenu(original,'raise'));
    f.study.edit({},'flop',{targetPotFraction:0.02});
    f.study.solve();expect(f.game()).toEqual(applyBettingMenu(original,'raise'));
    f.study.setMenu('original');f.study.solve();expect(f.game()).toEqual(original);
  });
  it('retains Custom when an edit makes the selected menu unavailable',()=>{
    const f=setup();f.study.edit(fastFlopExample(),'flop');f.study.setMenu('root');
    expect(f.state().menu).toBe('root');
    f.study.edit({actor:'1',oopActed:true,oopWager:'2',lastFullRaise:'2'});
    expect(f.state().menu).toBe('original');
    expect(f.state().menuNotice).toContain('facing-bet');
    f.study.solve();expect(f.game()).toEqual(riverGame(f.state().draft));
    f.study.edit({actor:'0',oopActed:false,oopWager:'0',lastFullRaise:'1'});
    expect(f.state().menu).toBe('original');
  });
  it('rejects a worker result that disagrees with the game identity of the preview',()=>{
    const f=setup();f.study.solve('f'.repeat(64));f.complete();
    expect(f.state().phase).toBe('error');
    expect(f.state().snapshot).toBeNull();
    expect(f.state().error?.message).toContain('different game');
  });
  it('invalidates results on edits, releases work and ignores late callbacks',()=>{
    const f=setup();f.study.solve();f.complete();f.study.act('check');f.view(['check']);
    f.study.edit({pot:'15'});expect(f.state().snapshot).toBeNull();expect(f.state().display).toBeNull();expect(f.state().path).toEqual(['check']);
    const state=f.state();f.complete();expect(f.state()).toBe(state);expect(f.transport.cancel).toHaveBeenCalled();
    f.study.solve();f.complete();expect(f.state().phase).toBe('restoring');expect(f.transport.view).toHaveBeenLastCalledWith(['check'],true);
    f.study.markResultFrame();expect(f.state().runtime?.clientElapsedMs).toBeUndefined();
    f.view(['check']);expect(f.state().phase).toBe('ready');expect(f.state().path).toEqual(['check']);expect(f.state().snapshot?.quality.startingPotBb).toBe(15);
    f.study.markResultFrame();expect(f.state().runtime?.clientElapsedMs).toBe(0);
  });
  it('keeps an invalid retained suffix visible and restores only its legal prefix',()=>{
    const f=setup();f.study.solve();f.complete();f.study.act('check');f.view(['check']);
    f.study.edit({oopStack:'50'});f.study.solve();f.complete();
    expect(f.state().unapplied).toEqual(['check']);f.view([]);
    expect(f.state().path).toEqual([]);expect(f.state().unapplied).toEqual(['check']);expect(f.state().notice).toContain('longest valid prefix');
    f.study.resetLine();f.view([]);expect(f.state().unapplied).toEqual([]);
  });
  it('warns at ten seconds across solving and first retained-line restoration',()=>{
    vi.useFakeTimers();
    try {
      const f=setup(Date.now);f.study.solve();f.complete();f.study.act('check');f.view(['check']);f.study.markResultFrame();
      f.study.edit({pot:'15'});f.study.solve();vi.advanceTimersByTime(4000);f.complete();
      expect(studySolvePending(f.state())).toBe(true);
      vi.advanceTimersByTime(5999);expect(f.state().overrun).toBe(false);
      vi.advanceTimersByTime(1);expect(f.state().overrun).toBe(true);
      expect(f.state().phase).toBe('restoring');
      expect(f.transport.view).toHaveBeenLastCalledWith(['check'],true);
      f.view(['check']);expect(studySolvePending(f.state())).toBe(false);expect(f.state().path).toEqual(['check']);
      f.study.markResultFrame();expect(f.state().runtime?.clientElapsedMs).toBe(10000);
    } finally { vi.useRealTimers(); }
  });
  it('cancels a pending restoration, retains the line and ignores its late reply and warning',()=>{
    vi.useFakeTimers();
    try {
      const f=setup(Date.now);f.study.solve();f.complete();f.study.act('check');f.view(['check']);
      f.study.edit({pot:'15'});f.study.solve();f.complete();
      expect(studySolvePending(f.state())).toBe(true);
      const previousCancels=f.transport.cancel.mock.calls.length;
      f.study.cancel();const cancelled=f.state();
      expect(f.transport.cancel.mock.calls).toHaveLength(previousCancels+1);
      expect(cancelled.phase).toBe('cancelled');expect(cancelled.snapshot).toBeNull();expect(cancelled.runtime).toBeNull();
      expect(cancelled.unapplied).toEqual(['check']);expect(studySolvePending(cancelled)).toBe(false);
      f.view(['check']);vi.advanceTimersByTime(10000);expect(f.state()).toBe(cancelled);
      f.study.solve();f.complete();expect(f.transport.view).toHaveBeenLastCalledWith(['check'],true);
      f.study.dispose();expect(vi.getTimerCount()).toBe(0);
    } finally { vi.useRealTimers(); }
  });
  it('prevents double actions, retries and resets while a view is in flight',()=>{
    const f=setup();f.study.solve();expect(f.study.solve()).toBe(false);f.complete();
    expect(f.study.act('check')).toBe(true);expect(f.study.act('check')).toBe(false);expect(f.study.retry()).toBe(false);expect(f.study.resetLine()).toBe(false);
    expect(f.transport.view).toHaveBeenCalledTimes(1);f.view(['check']);expect(f.study.act('unmodeled')).toBe(false);
    expect(f.study.act('check')).toBe(true);const review=testView(f.game(),['check']);f.view(['check','check'],review);
    expect(f.state().view?.state.phase).toBe('showdown');expect(f.state().path).toHaveLength(2);expect(f.state().display).toEqual(review);
  });
  it('preserves continuation actions when replacing a public card, without retraining',()=>{
    const f=setup();f.study.setStreet('turn');f.study.solve();f.complete();
    f.study.navigate(['check','check','card:1','check']);f.view(['check','check','card:1','check']);
    expect(f.study.replaceCard(2,2)).toBe(true);expect(f.transport.start).toHaveBeenCalledTimes(1);
    expect(f.transport.view).toHaveBeenLastCalledWith(['check','check','card:2','check'],true);
    f.view(['check','check','card:2','check']);expect(f.state().path).toEqual(['check','check','card:2','check']);
    expect(f.study.replaceCard(2,0)).toBe(false);expect(f.study.replaceCard(0,3)).toBe(false);expect(f.study.chooseCard(9)).toBe(false);
  });
  it('keeps the actual preceding decision board on all-in/chance/terminal review',()=>{
    const f=setup();f.study.setStreet('turn');f.study.solve();f.complete();
    f.study.navigate(['check','check','card:1','check','check']);
    const review=testView(f.game(),['check','check','card:1','check']);f.view(['check','check','card:1','check','check'],review);
    expect(f.state().display?.state.board).toEqual(review.state.board);expect(f.state().display?.path).toEqual(review.path);
    f.study.edit({ipStack:'100'});expect(f.state().display).toBeNull();expect(f.state().path).toHaveLength(5);
  });
  it('adds a size only by invalidating the game; never queries an off-tree action',()=>{
    const f=setup();f.study.edit({oopBet:'50%'});f.study.solve();f.complete();
    expect(f.study.addSize('66%')).toBe(true);expect(f.state().draft.oopBet).toBe('50%,66%');expect(f.state().snapshot).toBeNull();expect(f.transport.view).not.toHaveBeenCalled();
    expect(f.state().notice).toContain('Solve the revised game');f.study.solve();f.complete();expect(f.study.addSize('66%')).toBe(false);expect(f.state().snapshot).not.toBeNull();expect(f.state().error?.scope).toBe('size');
  });
  it('keeps the same strategy and line through audit cancellation or a memory refusal', () => {
    const f = setup();
    expect(f.study.audit()).toBe(false);
    f.study.solve();
    expect(f.study.audit()).toBe(false);
    f.complete();
    f.study.act('check');
    expect(f.study.audit()).toBe(false);
    f.view(['check']);
    const { snapshot, view } = f.state();
    expect(f.study.audit()).toBe(true);
    expect(f.study.act('check')).toBe(false);
    expect(f.study.solve()).toBe(false);
    expect(f.study.cancelAudit()).toBe(true);
    expect(f.study.cancelAudit()).toBe(false);
    expect(f.state().phase).toBe('auditing');
    const identity = { schemaVersion: 1, jobId: 1, gameKey: testKey, strategyKey: testStrategyKey, requestId: 1 } as const;
    f.emit({ ...identity, kind: 'audit-unverified', reason: 'Audit cancelled' });
    expect(f.state()).toMatchObject({ phase: 'ready', snapshot, view, auditUnverified: 'Audit cancelled', path: ['check'] });
    expect(f.study.audit()).toBe(true);
    f.emit({ ...identity, requestId: 2, kind: 'audit-unverified', reason: 'Combined memory budget exceeded' });
    expect(f.state()).toMatchObject({ phase: 'ready', snapshot, view, auditUnverified: 'Combined memory budget exceeded', path: ['check'] });
    expect(f.study.applyRecommendation()).toBe(false);
    expect(f.transport.start).toHaveBeenCalledTimes(1);
    expect(f.study.act('check')).toBe(true);
  });
  it('limits adaptive audits to qualified Standard Custom flops', () => {
    const f = setup();
    f.study.solve();
    f.complete();
    expect(f.study.audit(true)).toBe(false);

    f.study.edit(fastFlopExample(), 'flop', { targetPotFraction: 0.02 });
    f.study.solve();
    f.complete();
    expect(f.study.audit(true)).toBe(false);

    f.study.edit({}, 'flop', { targetPotFraction: 0.005 });
    f.study.setMenu('root');
    f.study.solve();
    f.complete();
    expect(f.study.audit(true)).toBe(false);

    f.study.setMenu('original');
    f.study.solve();
    expect(f.study.audit(true)).toBe(false);
    f.complete();
    expect(f.study.audit(true)).toBe(true);
    expect(f.transport.audit).toHaveBeenCalledExactlyOnceWith(true);
  });
  it('replays a retained adaptive menu exactly and undoes it without solving it again', () => {
    const f = setup();
    f.study.edit({ ...fastFlopExample(), pot: '2', flopOopBet: '', flopIpBet: '', maxRaises: '0' }, 'flop',
      { targetPotFraction: 0.005 });
    f.study.solve();
    f.complete();
    f.study.act('check');
    f.view(['check']);
    const base = f.game();
    const reference = buildAdaptiveGame(base);
    expect(reference.game).not.toEqual(buildExpandedGame(base).game);
    const { expandedSnapshot, ...result } = testExpandedAudit(base);
    const adaptive = { screenedCandidates: reference.screenedCandidates, legalCandidates: reference.legalCandidates, warmStart: true };
    const audit = { ...result.audit, candidates: reference.actions.map(({ path, actor, actionId, target }) =>
      ({ path, actor, actionId, wagerTargetChips: target, gainBb: 0.1 })) };
    const identity = { schemaVersion: 1, jobId: 1, requestId: 2, gameKey: testKey, strategyKey: testStrategyKey } as const;
    expect(f.study.audit(true)).toBe(true);
    f.emit({ ...identity, kind: 'audit', ...result, audit, adaptive, expandedSnapshot,
      retainedPolicy: { additions: reference.additions, snapshot: expandedSnapshot } });
    expect(f.state()).toMatchObject({ adaptiveAudit: adaptive, auditAdditions: reference.additions, path: ['check'] });
    expect(f.study.chooseReference()).toBe(true);
    expect(f.transport.activatePolicy).toHaveBeenLastCalledWith(reference.game, expandedSnapshot, ['check']);
    f.emit({ ...identity, requestId: 3, kind: 'policy-activated', snapshot: expandedSnapshot,
      view: { ...testView(reference.game, ['check']), gameKey: expandedSnapshot.gameKey, strategyKey: expandedSnapshot.strategyKey }, runtime: testRuntime });
    expect(f.state()).toMatchObject({ adaptiveAudit: adaptive, appliedExpansions: reference.additions, adaptiveExpansionBatch: 0, canReuseUndo: true });
    expect(f.study.canAuditAdaptively()).toBe(false);
    expect(f.study.undoLastExpansion()).toBe(true);
    expect(f.transport.activatePolicy).toHaveBeenLastCalledWith(base, testSnapshot(base), ['check']);
    f.emit({ ...identity, requestId: 4, kind: 'policy-activated', snapshot: testSnapshot(base),
      view: testView(base, ['check']), runtime: testRuntime });
    expect(f.state()).toMatchObject({ adaptiveExpansionBatch: null, appliedExpansions: [], path: ['check'] });
    expect(f.transport.start).toHaveBeenCalledTimes(1);

    expect(f.study.chooseReference()).toBe(true);
    f.emit({ ...identity, requestId: 5, kind: 'policy-activated', snapshot: expandedSnapshot,
      view: { ...testView(reference.game, ['check']), gameKey: expandedSnapshot.gameKey, strategyKey: expandedSnapshot.strategyKey }, runtime: testRuntime });
    f.study.solve();
    expect(f.game()).toEqual(reference.game);
  });
  it('applies only the selected size in a fresh solve, keeps the draft and menu, and compares matching references', () => {
    const f = setup();
    const draft = fastFlopExample();
    const options = { targetPotFraction: 0.005, memoryBudgetBytes: 1073741824 };
    f.study.edit(draft, 'flop', options);
    f.study.setMenu('root');
    f.study.solve();
    f.complete();
    f.study.act('check');
    f.view(['check']);
    const base = f.game();
    const result = testExpandedAudit(base);
    const identity = { schemaVersion: 1, jobId: 1, gameKey: testKey, strategyKey: testStrategyKey, requestId: 1 } as const;
    const audited = { ...identity, kind: 'audit', ...result } as const;
    f.study.audit();
    f.emit(audited);
    const size = f.state().recommendation;
    expect(size).not.toBeNull();
    expect(f.state().previousAudit).toBeNull();
    expect(f.study.applyRecommendation()).toBe(true);
    expect(f.study.applyRecommendation()).toBe(false);
    expect(f.state()).toMatchObject({ phase: 'solving', draft, menu: 'root', options, path: ['check'], appliedExpansions: [size], snapshot: null, audit: null });
    expect(f.transport.start).toHaveBeenCalledTimes(2);
    expect(f.game()).toEqual(buildExpandedGame(base, [size!]).game);
    expect(f.transport.start.mock.calls[1][1]).toEqual(options);
    f.complete();
    expect(f.transport.view).toHaveBeenLastCalledWith(['check'], true);
    f.view(['check']);
    const revised = testExpandedAudit(f.game());
    f.study.audit();
    f.emit({ ...audited, ...revised, jobId: 2, requestId: 2 });
    expect(f.state().previousAudit).toEqual(result.audit);
    f.study.audit();
    f.emit({ ...audited, ...revised, jobId: 2, requestId: 3, audit: { ...revised.audit, expandedStrategyKey: 'e'.repeat(64) } });
    expect(f.state().previousAudit).toBeNull();
    expect(f.state().status).toContain('comparison unavailable');
    expect(f.study.resetExpansions()).toBe(true);
    expect(f.state()).toMatchObject({ phase: 'dirty', draft, menu: 'root', options, path: ['check'], appliedExpansions: [] });
    f.study.solve();
    expect(f.game()).toEqual(base);
  });
  it('undoes one revision at a time and restores the original betting grid', () => {
    const f = setup();
    f.study.edit({ oopBet: '75%', ipBet: '75%', pot: '20' });
    f.study.solve();
    f.complete();
    const baseline = f.game();
    expect(f.study.undoLastExpansion()).toBe(false);
    const addOne = () => {
      f.study.audit();
      const result = testExpandedAudit(f.game());
      const [size] = expansionShortlist(f.game(), result.audit.candidates);
      const game = buildExpandedGame(f.game(), [size]).game;
      const trial = { size, snapshot: testSnapshot(game), audit: {
        ...testExpandedAudit(game).audit, expandedNashConvBb: 0.14,
      } };
      f.emit({ schemaVersion: 1, jobId: 1, gameKey: testKey, strategyKey: testStrategyKey, requestId: 1,
        kind: 'audit', ...result, riverTrials: [trial] });
      expect(f.study.applyRecommendation()).toBe(true);
      f.complete();
      expect(f.state()).toMatchObject({ replayedTrial: true, audit: trial.audit, previousAudit: result.audit });
    };
    addOne();
    const first = f.game();
    addOne();
    expect(f.state().appliedExpansions).toHaveLength(2);
    expect(f.study.undoLastExpansion()).toBe(true);
    expect(f.game()).toEqual(first);
    expect(f.study.undoLastExpansion()).toBe(false);
    f.complete();
    expect(f.study.undoLastExpansion()).toBe(true);
    expect(f.game()).toEqual(baseline);
    f.complete();
    expect(f.study.undoLastExpansion()).toBe(false);
  });
  it('promotes and undoes a full retained menu atomically without training again', () => {
    const f = setup();
    f.study.edit({ board: [0, 5, 10, 23], pot: '2', oopStack: '10', ipStack: '10',
      turnOopBet: '', turnIpBet: '', maxRaises: '0', allIn: false }, 'turn', { targetPotFraction: 0.005 });
    const draft = f.state().draft;
    f.study.solve(testKey);
    f.complete();
    const base = f.game();
    f.study.act('check');
    f.view(['check']);
    f.study.audit();
    const identity = { schemaVersion: 1, jobId: 1, requestId: 2, gameKey: testKey, strategyKey: testStrategyKey } as const;
    const result = testExpandedAudit(base);
    const { additions } = buildExpandedGame(base);
    const snapshot = result.expandedSnapshot;
    const reference = applyExpansionBatch(base, additions);
    f.emit({ ...identity, kind: 'audit', ...result, retainedPolicy: { additions, snapshot } });
    expect(f.study.chooseReference()).toBe(true);
    expect(f.state().phase).toBe('activating');
    expect(f.study.chooseReference()).toBe(false);
    expect(f.transport.activatePolicy).toHaveBeenLastCalledWith(reference, snapshot, ['check']);
    const promoted = { gameKey: snapshot.gameKey, strategyKey: snapshot.strategyKey };
    f.emit({ ...identity, requestId: 3, kind: 'policy-activated', snapshot,
      view: { ...testView(reference, ['check']), ...promoted }, runtime: testRuntime });
    expect(f.state()).toMatchObject({ phase: 'ready', draft, path: ['check'], appliedExpansions: additions,
      expansionBatchSizes: [additions.length], lastExpansionCount: additions.length, canReuseUndo: true, reusedOffer: true, reusedPolicyRuntime: true,
      previousAudit: result.audit, audit: { expandedNashConvBb: snapshot.quality.nashConvBb, candidates: [] } });
    f.study.navigate(['wager:1000']);
    f.emit({ ...identity, ...promoted, requestId: 4, kind: 'view',
      view: { ...testView(reference, ['wager:1000']), ...promoted } });
    expect(f.study.undoLastExpansion()).toBe(true);
    expect(f.transport.activatePolicy).toHaveBeenLastCalledWith(base, testSnapshot(base), ['wager:1000']);
    f.emit({ ...identity, ...promoted, requestId: 5, kind: 'policy-activated', snapshot: testSnapshot(base),
      view: testView(base), runtime: testRuntime });
    expect(f.state()).toMatchObject({ phase: 'ready', draft, path: [], unapplied: ['wager:1000'],
      appliedExpansions: [], expansionBatchSizes: [], lastExpansionCount: 0, canReuseUndo: false, reusedPolicyRuntime: true });
    expect(f.transport.start).toHaveBeenCalledTimes(1);
    expect(f.state().referenceOffer?.snapshot).toEqual(snapshot);
  });
  it('discards a pretested audit if the new solve has a different strategy key', () => {
    const f = setup();
    f.study.solve();
    f.complete();
    f.study.audit();
    const result = testExpandedAudit(f.game());
    const [size] = expansionShortlist(f.game(), result.audit.candidates);
    const snapshot = { ...testSnapshot(f.game()), strategyKey: 'f'.repeat(64) };
    const audit = { ...result.audit, baseStrategyKey: snapshot.strategyKey, expandedNashConvBb: 0.08 };
    f.emit({ schemaVersion: 1, jobId: 1, gameKey: testKey, strategyKey: testStrategyKey, requestId: 1,
      kind: 'audit', ...result, riverTrials: [{ size, snapshot, audit }] });
    expect(f.study.applyRecommendation()).toBe(true);
    f.complete();
    expect(f.state()).toMatchObject({ replayedTrial: false, audit: null, previousAudit: null });
  });
  it('discards a result from an audit invalidated by editing the inputs', () => {
    const f = setup();
    f.study.solve();
    f.complete();
    f.study.audit();
    const data = testExpandedAudit(f.game());
    f.study.edit({ pot: '20' });
    const edited = f.state();
    f.emit({ schemaVersion: 1, kind: 'audit', jobId: 1, requestId: 1, gameKey: testKey, strategyKey: testStrategyKey, ...data });
    expect(f.state()).toBe(edited);
    expect(f.study.applyRecommendation()).toBe(false);
  });
  it('retains configuration through worker failures/cancellation and retries exactly',()=>{
    const f=setup();f.study.edit({},'river',{targetPotFraction:0.001});f.study.solve();
    const inputs=f.transport.start.mock.calls[0].slice(0,2);
    f.emit({schemaVersion:1,kind:'error',jobId:1,gameKey:null,message:'missing WASM'});
    expect(f.state().error?.scope).toBe('solve');expect(f.state().snapshot).toBeNull();f.study.retry();expect(f.transport.start.mock.calls[1].slice(0,2)).toEqual(inputs);
    f.emit({kind:'overrun',jobId:2});expect(f.state().overrun).toBe(true);expect(f.state().options.targetPotFraction).toBe(0.001);
    f.study.cancel();expect(f.state().phase).toBe('cancelled');const state=f.state();f.complete();expect(f.state()).toBe(state);expect(f.state().draft).toEqual(expect.objectContaining({oopStack:'45'}));
  });
  it('keeps the verified decision after line errors and retries the same request',()=>{
    const f=setup();f.study.solve();f.complete();const original=f.state().view;f.study.navigate(['check']);
    f.emit({schemaVersion:1,kind:'error',jobId:1,gameKey:testKey,message:'view interrupted',requestId:1});
    expect(f.state().view).toBe(original);expect(f.state().snapshot).not.toBeNull();f.study.retry();expect(f.transport.view).toHaveBeenLastCalledWith(['check'],false);f.view(['check']);expect(f.state().error).toBeNull();
    f.transport.view.mockImplementation(()=>{throw Error('unavailable');});expect(f.study.navigate([])).toBe(false);expect(f.state().status).toContain('Line unavailable');expect(f.state().view?.path).toEqual(['check']);
  });
  it('reports field errors without starting a worker and retains all input text',()=>{
    const f=setup();f.study.edit({pot:'oops'});expect(f.study.solve()).toBe(false);expect(f.state().error?.field).toBe('pot');expect(f.state().draft.pot).toBe('oops');expect(f.transport.start).not.toHaveBeenCalled();
    f.study.edit({board:[]});f.study.solve();expect(f.state().error?.field).toBe('board');f.study.resetLine();expect(f.state().path).toEqual([]);
  });
  it('publishes stable snapshots and disposes the actual transport',()=>{
    const f=setup(), listener=vi.fn(), unsubscribe=f.study.subscribe(listener);expect(f.state()).toBe(f.state());f.study.solve();f.complete();f.study.markResultFrame();expect(f.state().runtime?.clientElapsedMs).toBe(0);
    const count=listener.mock.calls.length;unsubscribe();f.study.edit({pot:'30'});expect(listener).toHaveBeenCalledTimes(count);f.study.dispose();expect(f.transport.dispose).toHaveBeenCalledOnce();
  });
});

describe('live play on a qualified study', () => {
  const frame = (view: RiverView, hero: 0 | 1) => ({
    hero, heroKey: view.rows[0].comboKey, opponentKey: null,
    startPath: view.path, path: view.path, state: view.state, actions: view.actions,
    feedback: [], ranges: [[], []] as [[], []], opponentRange: [], settlement: null,
  });
  it('keeps the original decision and suppresses concurrent moves and audits', () => {
    const f = setup();
    expect(f.study.dealLive(0)).toBe(false);
    f.study.solve(); f.complete();
    f.study.act('check'); f.view(['check']);
    const original = f.state().view!;
    const hand = frame(original, 1);
    expect(f.study.dealLive(1, hand.heroKey)).toBe(true);
    expect(f.transport.live).toHaveBeenCalledWith({ kind: 'deal', hero: 1, heroKey: hand.heroKey, path: ['check'] });
    expect(f.study.dealLive(1)).toBe(false);
    expect(f.study.navigate([])).toBe(false);
    const reply = { schemaVersion: 1, jobId: 1, kind: 'live', gameKey: testKey, strategyKey: testStrategyKey, requestId: 1, frame: hand } as const;
    f.emit(reply);
    expect(f.state().live).toEqual(hand);
    expect(f.study.audit()).toBe(false);
    expect(f.study.solve()).toBe(false);
    expect(f.study.dealLive(0)).toBe(false);
    expect(f.study.actLive('not-modeled')).toBe(false);
    expect(f.study.actLive('check')).toBe(true);
    expect(f.study.actLive('check')).toBe(false);
    expect(f.transport.live).toHaveBeenLastCalledWith({ kind: 'act', actionId: 'check', path: ['check'] });
    f.study.endLive();
    expect(f.transport.endLive).toHaveBeenCalledTimes(1);
    f.emit(reply);
    expect(f.state().live).toBeNull();
    expect(f.state().view).toBe(original);
    expect(f.study.resetLine()).toBe(true);
    expect(f.transport.start).toHaveBeenCalledTimes(1);
  });

  it('recovers from a refused deal and drops a pending hand on edit', () => {
    const f = setup();
    f.study.solve(); f.complete();
    const hand = frame(f.state().view!, 0);
    f.study.dealLive(0);
    f.emit({ schemaVersion: 1, jobId: 1, kind: 'live-unavailable', gameKey: testKey, strategyKey: testStrategyKey,
      requestId: 1, reason: 'No compatible deal' });
    expect(f.state().liveError).toBe('No compatible deal');
    expect(f.study.dealLive(0)).toBe(true);
    f.study.edit({ pot: '20' });
    f.emit({ schemaVersion: 1, jobId: 1, kind: 'live', gameKey: testKey, strategyKey: testStrategyKey, requestId: 2, frame: hand });
    expect(f.state()).toMatchObject({ liveError: null, live: null, livePending: false, snapshot: null, phase: 'dirty' });
  });
});

describe('qualified decision replays and new preflop roots', () => {
  it('only exposes the active qualified game and accounts for retained WASM across navigation', () => {
    const f = setup();
    expect(f.study.decisionSource(f.state())).toBeUndefined();
    f.study.solve(); f.complete();
    const ready = f.state();
    const source = f.study.decisionSource(ready)!;
    expect(source.game).toBe(f.game());
    expect(source.snapshot).toBe(ready.snapshot);
    expect(source.retainedMemoryBytes).toBe(testRuntime.wasmMemoryBytes + 8 * 1024 * 1024);
    f.study.act('check');
    expect(f.study.decisionSource(ready)).toBeUndefined();
    expect(f.study.decisionSource(f.state())).toBeUndefined();
    f.view(['check']);
    expect(f.study.decisionSource(f.state())?.game).toBe(source.game);
    f.study.audit();
    expect(f.study.decisionSource(f.state())).toBeUndefined();
    f.emit({ schemaVersion: 1, kind: 'audit-unverified', gameKey: testKey, jobId: 1, requestId: 1,
      strategyKey: testStrategyKey, reason: 'Audit cancelled', runtime: { ...testRuntime, wasmMemoryBytes: 2 ** 24 } });
    expect(f.study.decisionSource(f.state())!.retainedMemoryBytes).toBe(2 ** 24 + 8 * 1024 * 1024);
    f.study.audit();
    f.emit({ schemaVersion: 1, kind: 'audit-unverified', gameKey: testKey, jobId: 1, requestId: 2,
      strategyKey: testStrategyKey, reason: 'Audit cancelled' });
    expect(f.study.decisionSource(f.state())!.retainedMemoryBytes).toBeGreaterThanOrEqual(ready.options.memoryBudgetBytes);
    f.study.edit({ pot: '5' });
    expect(f.study.decisionSource(f.state())).toBeUndefined();
    f.study.solve(); f.complete(); f.view(['check']);
    expect(f.study.decisionSource(f.state())!.retainedMemoryBytes).toBe(source.retainedMemoryBytes);
  });
  it.each(['single', 'threeBet', 'fourBet', 'fiveBet'] as const)('loads the expanded %s chart directly and invalidates its label on manual edits', line => {
    const f = setup();
    const input = { depth: 200, board: 'Ac Jd 7h', line } as const;
    const result = buildDeepSetup({ ...input, expanded: true });
    f.study.edit({}, 'flop', { targetPotFraction: .02 });
    expect(f.study.loadDeepSpot(result)).toBe(true);
    expect(usesExpandedChartTree(f.state())).toBe(true);
    expect(f.state().options).toEqual({
      targetPotFraction: .005, memoryBudgetBytes: line === 'single' ? 4_000_000_000 : 2 * 1024 ** 3,
    });
    f.study.solve();
    expect(f.game()).toEqual(result.game);
    f.complete();
    expect(f.study.decisionSource(f.state())?.game).toEqual(result.game);
    f.study.edit({}, 'flop', { targetPotFraction: .001 });
    expect(usesExpandedChartTree(f.state())).toBe(true);
    f.study.setMenu('wide');
    expect(usesExpandedChartTree(f.state())).toBe(false);
    f.study.setMenu('original');
    expect(usesExpandedChartTree(f.state())).toBe(true);
    f.study.edit({ flopIpRaise: '' });
    expect(usesExpandedChartTree(f.state())).toBe(false);
    expect(f.study.loadDeepSpot(buildDeepSetup(input))).toBe(true);
    expect(usesExpandedChartTree(f.state())).toBe(false);
    expect(f.state().options).toEqual({ targetPotFraction: .001, memoryBudgetBytes: 2 * 1024 ** 3 });
  });

  it('imports a weighted draft from the root, discards the previous path and clears metadata on custom inputs', () => {
    const f = setup();
    const draft = fastFlopExample();
    const result = {
      draft, game: riverGame(draft), hero: { seat: 0 as const, comboKey: 42 },
      metadata: { depth: 200 as const, line: 'single' as const, board: draft.board,
        potBb: 6, stackBb: 13, usedCombos: [3,3], availableCombos: [3,3] },
    } satisfies import('./deep-setup').DeepSetupResult;
    f.study.solve(); f.complete(); f.study.act('check');
    expect(f.study.loadDeepSpot(result)).toBe(false);
    f.view(['check']);
    expect(f.study.loadDeepSpot({ ...result, metadata: { ...result.metadata, availableCombos: [4,5] } })).toBe(false);
    expect(f.study.loadDeepSpot(result)).toBe(true);
    expect(f.state()).toMatchObject({ path: [], unapplied: [], street: 'flop', menu: 'original',
      options: { memoryBudgetBytes: 2 * 1024 ** 3, targetPotFraction: .005 },
      deep: { hero: result.hero, metadata: result.metadata } });
    f.study.solve(); f.complete();
    expect(f.game()).toEqual(result.game);
    expect(f.transport.view).toHaveBeenCalledTimes(1);
    f.study.edit({ ipBet: '10%' }, 'flop', { targetPotFraction: .001 });
    expect(f.state().deep?.hero).toEqual(result.hero);
    f.study.loadDeepSpot(result);
    expect(f.state().options).toEqual({ targetPotFraction: .001, memoryBudgetBytes: 2 * 1024 ** 3 });
    f.study.edit({}, 'flop', { targetPotFraction: .02 });
    expect(f.state().options.targetPotFraction).toBe(.005);
    f.study.edit({ ipRange: 'KK' }, 'flop', { targetPotFraction: .02 });
    expect(f.state().options.targetPotFraction).toBe(.02);
    expect(f.state().deep).toBeUndefined();
  });
});
