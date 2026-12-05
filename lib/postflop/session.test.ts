import { describe, expect, it, vi } from 'vitest';
import { PostflopStudy } from './session';
import type { RiverUpdate } from './client';
import { testKey, testRuntime, testSnapshot, testView } from './test-support';
import type { PostflopGameSpec, RiverView } from './types';
function setup() {
  const transport={start:vi.fn(),view:vi.fn(),cancel:vi.fn(),dispose:vi.fn()};
  const study=new PostflopStudy(transport,()=>100);
  const game=()=>transport.start.mock.calls.at(-1)![0] as PostflopGameSpec;
  const emit=(event:RiverUpdate,index=transport.start.mock.calls.length-1)=>transport.start.mock.calls[index][2](event);
  const complete=()=>emit({schemaVersion:1,kind:'complete',jobId:1,gameKey:testKey,snapshot:testSnapshot(game()),view:testView(game()),runtime:testRuntime});
  const view=(path:string[],review?:RiverView)=>emit({schemaVersion:1,kind:'view',jobId:1,gameKey:testKey,requestId:1,view:testView(game(),path),review});
  return {study,transport,game,emit,complete,view,state:study.getSnapshot};
}
describe('general study session interface',()=>{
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
