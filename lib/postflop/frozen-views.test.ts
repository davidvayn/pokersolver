import { describe, expect, it, vi } from 'vitest';
import { FrozenViews } from './frozen-views';
import { testGame, testKey, testStrategyKey, testView } from './test-support';

describe('exact pinned continuation reuse', () => {
  const source = () => vi.fn((strategy: string, raw: string) => JSON.stringify({...testView(testGame(),JSON.parse(raw)),strategyKey:strategy}));
  it('reuses only the same public line and returns mutation-isolated data', () => {
    const read = source(), cache = new FrozenViews(testKey,testStrategyKey,read,100000);
    const first = cache.read(testStrategyKey,[]); first.rows[0].probabilities[0]=0;
    expect(cache.read(testStrategyKey,[]).rows[0].probabilities).toEqual([1]);
    expect(read).toHaveBeenCalledTimes(1);
    cache.read(testStrategyKey,['check']); expect(read).toHaveBeenCalledTimes(2);
    expect(() => cache.read('changed-policy',[])).toThrow(/strategy-key/);
    expect(read).toHaveBeenCalledTimes(2);
  });
  it('never carries values to a new game/session even with the same line', () => {
    const read=source(); new FrozenViews(testKey,testStrategyKey,read,100000).read(testStrategyKey,[]);
    new FrozenViews(testKey,testStrategyKey,read,100000).read(testStrategyKey,[]);
    expect(read).toHaveBeenCalledTimes(2);
    expect(() => new FrozenViews('new-game',testStrategyKey,read,100000).read(testStrategyKey,[])).toThrow(/identity/);
  });
  it('evicts least recently used payloads within its explicit string quota', () => {
    const read=source(), size=2*(JSON.stringify(testView(testGame(),['check'])).length+JSON.stringify(['check']).length);
    const cache=new FrozenViews(testKey,testStrategyKey,read,size*2);
    cache.read(testStrategyKey,[]); cache.read(testStrategyKey,['check']); cache.read(testStrategyKey,[]);
    cache.read(testStrategyKey,['check','check']); cache.read(testStrategyKey,[]);
    expect(read).toHaveBeenCalledTimes(3);
    cache.read(testStrategyKey,['check']); expect(read).toHaveBeenCalledTimes(4);
  });
  it('bypasses oversized entries and never memoizes missing/invalid results', () => {
    const read=source(), cache=new FrozenViews(testKey,testStrategyKey,read,1);
    cache.read(testStrategyKey,[]); cache.read(testStrategyKey,[]); expect(read).toHaveBeenCalledTimes(2);
    read.mockImplementationOnce(()=>{throw new Error('action: unavailable');});
    expect(()=>cache.read(testStrategyKey,['bad'])).toThrow(/action:/);
    cache.read(testStrategyKey,[]); expect(read).toHaveBeenCalledTimes(4);
    const mismatch=new FrozenViews(testKey,testStrategyKey,()=>JSON.stringify(testView()),100000);
    expect(()=>mismatch.read(testStrategyKey,['check'])).toThrow(/identity/);
  });
});
