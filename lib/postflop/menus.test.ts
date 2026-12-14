import { readFileSync } from 'node:fs';
import { beforeAll, describe, expect, it } from 'vitest';
import { benchmarkGame } from './fixtures';
import { applyBettingMenu, BETTING_MENUS, prepareBettingMenu } from './menus';
import * as wasm from './pkg/postflop_core.js';
import { fastFlopExample, riverGame, type RiverDraft } from './study';
import type { CoreReply, PostflopGameSpec } from './types';

const flopGame = (patch: Partial<RiverDraft> = {}) => riverGame({
  ...fastFlopExample(), board: [0, 5, 10], oopRange: 'AsAh:0.5,QsQh:0.25', ipRange: 'KsKh:0.75,JsJh',
  oopStack: '25', ipStack: '20', maxRaises: '', ...patch,
});

function inspect(game: PostflopGameSpec, ...path: string[]) {
  const reply = JSON.parse(wasm.postflop_request(JSON.stringify({ schemaVersion: 1, op: 'replay', game,
    events: path.map(id => id.startsWith('card:') ? { kind: 'card', card: Number(id.slice(5)) } : { kind: 'action', id }),
  }))) as CoreReply;
  if (!reply.ok) throw new Error(`${reply.error.code}: ${reply.error.message}`);
  return reply.result;
}

const ids = (game: PostflopGameSpec, ...path: string[]) => inspect(game, ...path).actions.map(action => action.id);

describe('explicit postflop betting menus', () => {
  beforeAll(() => { wasm.initSync({ module: readFileSync('lib/postflop/pkg/postflop_core_bg.wasm') }); });

  it('offers an actual pot raise as well as a shove in the opt-in weighted example', () => {
    const example = applyBettingMenu(riverGame(fastFlopExample()), 'raise');
    expect(example.ranges.map(r => r.length)).toEqual([3, 3]);
    expect(ids(example)).toEqual(['check', 'wager:1980', 'wager:4500', 'wager:7500', 'wager:13000']);
    expect(ids(example, 'wager:1980')).toEqual(['fold', 'call', 'wager:11940', 'wager:13000']);
  });

  it('preserves submitted game inputs and uses the same native-generated opening actions', () => {
    const original = flopGame({ flopIpBet: '50%,100%', flopIpRaise: '50%,100%', turnOopBet: '62%' });
    const saved = structuredClone(original);
    const keys = new Set<string>();
    for (const { value } of BETTING_MENUS) {
      const candidate = applyBettingMenu(original, value);
      const { betting, ...root } = candidate;
      expect({ ...root, betting: original.betting }).toEqual(saved);
      expect(betting.includeAllIn).toBe(true);
      expect(ids(candidate)).toEqual(['check', 'wager:1980', 'wager:4500', 'wager:7500', 'wager:20000']);
      keys.add(inspect(candidate).gameKey);
    }
    expect(keys.size).toBe(4);
    expect(applyBettingMenu(original, 'original')).toBe(original);
    expect(original).toEqual(saved);
  });

  it('keeps the entire wide starting street and models only 75% and the optional all-in later', () => {
    const original = flopGame({ flopIpBet: '50%,100%', flopIpRaise: '50%,100%' });
    const wide = applyBettingMenu(original, 'wide');
    expect(wide.betting.streets[0]).toBe(original.betting.streets[0]);
    expect(wide.betting.maxRaises).toBeNull();
    expect(ids(wide, 'check')).toEqual(ids(original, 'check'));
    expect(ids(wide, 'wager:1980')).toEqual(ids(original, 'wager:1980'));
    expect(ids(wide, 'check', 'check', 'card:23')).toEqual(['check', 'wager:4500', 'wager:20000']);
    expect(ids(wide, 'check', 'check', 'card:23', 'wager:4500')).toEqual(['fold', 'call', 'wager:20000']);
  });

  it('uses pot-after-call raises or an all-in and enforces the starting-street cap', () => {
    const original = flopGame({ flopIpBet: '50%,100%' });
    const root = applyBettingMenu(original, 'root');
    const raise = applyBettingMenu(original, 'raise');
    expect(ids(root, 'check')).toEqual(['check', 'wager:4500', 'wager:20000']);
    expect(ids(root, 'wager:1980')).toEqual(['fold', 'call', 'wager:20000']);
    expect(ids(raise, 'wager:1980')).toEqual(['fold', 'call', 'wager:11940', 'wager:20000']);
    expect(ids(raise, 'wager:1980', 'wager:11940')).toEqual(['fold', 'call']);
    const checked = flopGame({ actor: '1', oopActed: true, flopIpBet: '50%,100%' });
    expect(ids(applyBettingMenu(checked, 'raise'))).toEqual(ids(checked));
    const noAllIn = applyBettingMenu(flopGame({ allIn: false, maxRaises: '0' }), 'raise');
    expect(noAllIn.betting.includeAllIn).toBe(false);
    expect(ids(noAllIn, 'check')).toEqual(['check', 'wager:4500']);
    expect(ids(noAllIn, 'wager:1980')).toEqual(['fold', 'call']);
  });

  it('deduplicates capped sizes and enforces the minimum through the core', () => {
    const raise = applyBettingMenu(flopGame({ oopStack: '12', ipStack: '5', minBet: '3', lastFullRaise: '3' }), 'raise');
    expect(ids(raise)).toEqual(['check', 'wager:4500', 'wager:5000']);
    expect(ids(raise, 'wager:4500')).toEqual(['fold', 'call', 'wager:5000']);
    expect(ids(raise, 'wager:4500', 'wager:5000')).toEqual(['fold', 'call']);
  });

  it('keeps river and short-wager controls exactly unchanged for all menus', () => {
    for (const id of ['river-rainbow', 'river-stress-deep-full', 'flop-stress-facing-short', 'turn-stress-facing-short', 'river-stress-facing-short']) {
      const control = benchmarkGame(id);
      for (const { value } of BETTING_MENUS) expect(applyBettingMenu(control, value)).toBe(control);
    }
    const shortCall = flopGame({ actor: '1', oopActed: true, oopWager: '3', ipStack: '2', lastFullRaise: '3' });
    expect(inspect(applyBettingMenu(shortCall, 'raise')).actions).toEqual([
      { id: 'fold', kind: 'fold', target: null, allIn: false },
      { id: 'call', kind: 'call', target: null, allIn: true },
    ]);
    const unreopened = flopGame({ ipActed: true, oopActed: true, ipWager: '0.5', ipStack: '0' });
    expect(ids(applyBettingMenu(unreopened, 'root'))).toEqual(['fold', 'call']);
  });

  it('preserves current facing-bet responses and already-used caps or retains Custom', () => {
    const facing = flopGame({ actor: '1', oopActed: true, oopWager: '3', lastFullRaise: '3', flopIpRaise: '100%' });
    expect(prepareBettingMenu(facing, 'root').reason).toContain('facing-bet');
    expect(applyBettingMenu(facing, 'root')).toBe(facing);
    for (const menu of ['wide', 'raise'] as const) {
      const candidate = applyBettingMenu(facing, menu);
      expect(candidate).not.toBe(facing);
      expect(ids(candidate)).toEqual(ids(facing));
    }
    const capped = flopGame({ ipActed: true, oopWager: '2', ipWager: '5', lastFullRaise: '3', raises: '1', maxRaises: '1' });
    const capPreserved = applyBettingMenu(capped, 'raise');
    expect(capPreserved).not.toBe(capped);
    expect(ids(capPreserved)).toEqual(['fold', 'call']);
    const twiceRaised = flopGame({ ipActed: true, oopWager: '5', ipWager: '11', lastFullRaise: '6', raises: '2' });
    expect(prepareBettingMenu(twiceRaised, 'raise').reason).toContain('2 raises already made');
    expect(applyBettingMenu(twiceRaised, 'raise')).toBe(twiceRaised);
    const wide = applyBettingMenu(twiceRaised, 'wide');
    expect(wide).not.toBe(twiceRaised);
    expect(ids(wide)).toEqual(ids(twiceRaised));
  });
});
