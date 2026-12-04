import { describe, expect, it } from 'vitest';
import { exactRange, flopExample, initialRiverDraft, pathEventLabel, riverGame } from './study';
describe('river editor input preservation', () => {
  it('preserves exact/suit weights and rejects silent parser repairs', () => {
    expect(exactRange('AsKh:0.5')).toHaveLength(1); expect(exactRange('random')).toHaveLength(1326);
    for (const bad of ['AA:banana', 'AA:1x', 'AsAs', 'AA,AA', 'AA:2', 'AA:-1', 'AA:0.5:0.5', 'AAjunk', 'AKsfoo', 'AKx', 'TTs', 'TKs+', '']) expect(() => exactRange(bad), bad).toThrow();
    expect(exactRange('66-99,A5s-A2s,AKo')).toHaveLength(52);
  });
  it('keeps separate seat sizes, integer amounts, current wagers and explicit bounds', () => {
    const game = riverGame({ ...initialRiverDraft, oopBet: '33%,8bb', ipBet: '75%', oopWager: '2.125', actor: '1', oopActed: true, lastFullRaise: '2.125' });
    expect(game.streetBets).toEqual([2125, 0]); expect(game.toAct).toBe(1);
    expect(game.betting.streets[2].bets[0]).toEqual([{ kind: 'pot', basisPoints: 3300 }, { kind: 'to', chips: 8000 }]);
    expect(game.betting.streets[2].bets[1]).toEqual([{ kind: 'pot', basisPoints: 7500 }]);
    for (const patch of [{ pot: '1.0001' }, { board: [0, 1] }, { maxRaises: '-1' }, { oopRaise: '1,2,3,4' }]) expect(() => riverGame({ ...initialRiverDraft, ...patch })).toThrow();
  });
  it('keeps three independent street grids, ordered card labels and explicit example settings',()=>{
    const draft=flopExample(), game=riverGame({...draft,flopOopBet:'33%',turnOopBet:'75%',oopBet:'125%'});
    expect(game.board).toHaveLength(3); expect(game.stacks).toEqual([10000,10000]);expect(game.betting.maxRaises).toBe(1);
    expect(game.betting.streets.map(g=>g.bets[0])).toEqual([[{kind:'pot',basisPoints:3300}],[{kind:'pot',basisPoints:7500}],[{kind:'pot',basisPoints:12500}]]);
    const line=['check','check','card:1','check','check','card:2'];expect(pathEventLabel(line,2,3)).toBe('Turn 2d');expect(pathEventLabel(line,5,3)).toBe('River 2h');
    expect(()=>riverGame({...initialRiverDraft,flopOopBet:'invalid'})).not.toThrow();expect(()=>riverGame({...draft,flopOopBet:'invalid'})).toThrow();
  });
  it('keeps independent turn/river grids and preserves root arrival order', () => {
    const game = riverGame({ ...initialRiverDraft, board: [51,29,0,18], turnOopBet: '50%', turnIpBet: '125%', oopBet: '33%,75%', ipBet: '8bb' });
    expect(game.board).toEqual([51,29,0,18]);
    expect(game.betting.streets[1].bets).toEqual([[{ kind: 'pot', basisPoints: 5000 }], [{ kind: 'pot', basisPoints: 12500 }]]);
    expect(game.betting.streets[2].bets[1]).toEqual([{ kind: 'to', chips: 8000 }]);
    expect(game.betting.streets[1]).not.toBe(game.betting.streets[2]);
    expect(() => riverGame({ ...initialRiverDraft, turnOopBet: 'invalid' })).not.toThrow();
    expect(() => riverGame({ ...initialRiverDraft, board: [51,29,0,18], turnOopBet: 'invalid' })).toThrow();
  });
});
