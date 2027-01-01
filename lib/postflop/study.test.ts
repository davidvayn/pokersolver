import { describe, expect, it } from 'vitest';
import { addStudySize, configuredStudyGame, exactRange, flopExample, initialRiverDraft, pathEventLabel, riverGame, riverStrategy, StudyInputError } from './study';
import { testGame, testView } from './test-support';
import { buildHandClassBreakdown } from '@/lib/combo-breakdown';
describe('river editor input preservation', () => {
  it('exposes minimum bets, unlimited raises and field-specific errors',()=>{
    expect(riverGame({...initialRiverDraft,minBet:'0.25',maxRaises:''}).betting).toMatchObject({minBet:250,maxRaises:null});
    for(const [key,value] of [['minBet','0'],['oopBet','0%'],['ipRaise','0bb'],['raises','65536'],['oopRange','wrong']] as const){try{riverGame({...initialRiverDraft,[key]:value});throw Error('accepted invalid input');}catch(e){expect(e).toBeInstanceOf(StudyInputError);expect((e as StudyInputError).field).toBe(key);}}
  });
  it('adds only one explicit seat/street size, with duplicate and grid limits',()=>{
    const view=testView(testGame([0,5,10,23]));expect(addStudySize(initialRiverDraft,view,'66%')).toEqual({turnOopBet:'75%,66%'});
    view.state.toAct=1;view.state.streetBets=[2000,0];expect(addStudySize(initialRiverDraft,view,'8bb')).toEqual({turnIpRaise:'100%,8bb'});
    for(const text of ['100%','', '50%,75%'])expect(()=>addStudySize(initialRiverDraft,view,text)).toThrow();
    expect(()=>addStudySize({...initialRiverDraft,turnIpRaise:'50%,75%,100%'},view,'150%')).toThrow();
  });
  it('preserves tiny positive combo support and only rescales display weights',()=>{
    const game=testGame(),view=testView(game);view.rows[0].posteriorWeight=0.000001;
    const node=riverStrategy(view),row=node.rows[0];expect(row.combos_data![0].weight).toBe(1);expect(row.actions[0].freq).toBe(1);expect(row.ev).toBe(5);
    expect(row.posteriorWeight).toBe(0.000001);
    expect(row.combos_data![0].posteriorWeight).toBe(0.000001);
    row.combos_data![0].weight=1e-8;expect(buildHandClassBreakdown(row.class,row,view.state.board).activeCombos).toBe(1);
  });
  it('retains the frozen mix without inventing a range share on zero-reach lines', () => {
    const view = testView();
    view.zeroReach = true;
    view.rows[0].posteriorWeight = 0;
    const row = riverStrategy(view).rows[0];
    expect(row.posteriorWeight).toBeNull();
    expect(row.combos_data![0]).toMatchObject({ posteriorWeight: null, weight: 0 });
    expect(row.actions[0].freq).toBe(1);
  });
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
  it('overlays a recommended size on the exact configured preset and preserves the editable draft', () => {
    const draft = { ...flopExample(), pot: '20', oopStack: '60', ipStack: '60', flopOopBet: '75%', turnOopBet: '10%' };
    const original = structuredClone(draft);
    const baseline = configuredStudyGame(draft, 'flop', 'root');
    const addHalfPot = { actor: 0, kind: 'bet', basisPoints: 5000 } as const;
    const addTiny = { actor: 0, kind: 'bet', basisPoints: 500 } as const;
    const revised = configuredStudyGame(draft, 'flop', 'root', [addHalfPot, addTiny]);
    expect(draft).toEqual(original);
    expect(revised.custom).toEqual(baseline.custom);
    expect(revised.game.betting.streets[0].bets[0]).toEqual([
      { kind: 'pot', basisPoints: 500 }, { kind: 'pot', basisPoints: 5000 }, { kind: 'pot', basisPoints: 7500 },
    ]);
    expect(revised.game.betting.streets.slice(1)).toEqual(baseline.game.betting.streets.slice(1));
    expect(revised.game.betting.maxRaises).toBe(baseline.game.betting.maxRaises);
    expect(() => configuredStudyGame(draft, 'flop', 'root', [addHalfPot, addTiny, { ...addTiny, basisPoints: 1000 }]))
      .toThrow('no longer available');
  });
  it('keeps the unused grids in the identity of a revised river game', () => {
    const draft = { ...initialRiverDraft, pot: '20', oopStack: '60', ipStack: '60', oopBet: '75%' };
    const before = configuredStudyGame(draft, 'river', 'original');
    const after = configuredStudyGame(draft, 'river', 'original', [{ actor: 0, kind: 'bet', basisPoints: 500 }]);
    expect(after.game.betting.streets.slice(0, 2)).toEqual(before.game.betting.streets.slice(0, 2));
    expect(after.game.betting.streets[2].bets[0]).toEqual([{ kind: 'pot', basisPoints: 500 }, { kind: 'pot', basisPoints: 7500 }]);
  });
  it('replays a verified river batch whose raise needs a bet from the same batch', () => {
    const draft = { ...initialRiverDraft, pot: '20', oopStack: '60', ipStack: '60',
      oopBet: '', ipBet: '', oopRaise: '', ipRaise: '', maxRaises: '1' };
    const additions = [{ actor: 1, kind: 'raise', basisPoints: 5000 }, { actor: 0, kind: 'bet', basisPoints: 5000 }] as const;
    const original = configuredStudyGame(draft, 'river', 'original');
    expect(() => configuredStudyGame(draft, 'river', 'original', additions)).toThrow('no longer available');
    const revised = configuredStudyGame(draft, 'river', 'original', additions, [2]);
    expect(revised.custom).toEqual(original.game);
    expect(revised.game.betting.streets[2]).toEqual({
      bets: [[{ kind: 'pot', basisPoints: 5000 }], []],
      raises: [[], [{ kind: 'pot', basisPoints: 5000 }]],
    });
  });
});
