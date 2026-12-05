import { describe, expect, it, vi } from 'vitest';
import { restoreStudyLine, reviewStudyLine } from './restore';
import { testGame, testView } from './test-support';
describe('qualified line restoration',()=>{
  it('preserves complete legal lines and the longest legal prefix of changed trees',()=>{
    const read=vi.fn((path:string[])=>{if(path.includes('wager:5000'))throw 'action: size removed';return testView(testGame(),path);});
    expect(restoreStudyLine(read,['check']).path).toEqual(['check']);
    expect(restoreStudyLine(read,['check','wager:5000','call'],true).path).toEqual(['check']);
    expect(()=>restoreStudyLine(read,['wager:5000'])).toThrow();
    const blocked=vi.fn((path:string[])=>{if(path.length)throw Error('card: blocked');return testView();});expect(restoreStudyLine(blocked,['card:0'],true).path).toEqual([]);
  });
  it('never turns corrupt data, wrong identity, root failures or excess depth into a prefix',()=>{
    for(const error of ['strategy-key: wrong', 'numerics: NaN', 'unfinished: unavailable',new SyntaxError('bad JSON')]){
      const read=vi.fn(()=>{throw error;});expect(()=>restoreStudyLine(read,['check'],true)).toThrow();expect(read).toHaveBeenCalledOnce();
    }
    expect(()=>restoreStudyLine(()=>{throw 'action: root';},[],true)).toThrow();expect(()=>restoreStudyLine(()=>testView(),Array(129).fill('check'),true)).toThrow();
  });
  it('finds the closest real decision and reuses only an exact cached prefix',()=>{
    const game=testGame([0,5,10,23]),path=['check','check','card:1','check','check'];
    const read=vi.fn((p:string[])=>testView(game,p)),terminal=testView(game,path);
    expect(reviewStudyLine(read,terminal,testView(game,[]))?.path).toEqual(path.slice(0,4));expect(read).toHaveBeenCalledOnce();
    read.mockClear();const cached=testView(game,path.slice(0,4));expect(reviewStudyLine(read,terminal,cached)).toBe(cached);expect(read).not.toHaveBeenCalled();
    expect(reviewStudyLine(read,cached,null)).toBeUndefined();
  });
});
