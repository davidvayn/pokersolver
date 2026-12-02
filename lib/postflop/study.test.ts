import { describe, expect, it } from 'vitest';
import { exactRange, initialRiverDraft, riverGame } from './study';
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
    for (const patch of [{ pot: '1.0001' }, { board: [0, 1, 2] }, { maxRaises: '-1' }, { oopRaise: '1,2,3,4' }]) expect(() => riverGame({ ...initialRiverDraft, ...patch })).toThrow();
  });
});
