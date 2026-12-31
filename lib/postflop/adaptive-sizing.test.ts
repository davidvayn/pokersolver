import { readFileSync } from 'node:fs';
import { beforeAll, describe, expect, it } from 'vitest';
import { comboKey } from '@/lib/cards';
import { gridSizes, selectAdaptiveSizes } from './adaptive-sizing';
import { applyExpansionBatch, buildAdaptiveGame, referenceExpansionFits } from './expansion';
import * as wasm from './pkg/postflop_core.js';
import type { CoreReply, CoreStreetGrid, PostflopGameSpec } from './types';

function study(overrides: Partial<PostflopGameSpec> = {}): PostflopGameSpec {
  const emptyGrid = (): CoreStreetGrid => ({ bets: [[], []], raises: [[], []] });
  return {
    schemaVersion: 1, unitsPerBb: 1000, board: [48, 37, 22], potBeforeStreet: 2000, stacks: [100_000, 100_000],
    streetBets: [0, 0], toAct: 0, acted: [false, false], lastFullRaise: 1000, raises: 0,
    ranges: [[{ comboKey: comboKey(50, 51), weight: 1 }], [{ comboKey: comboKey(44, 45), weight: 1 }]],
    betting: { minBet: 1000, maxRaises: 0, includeAllIn: true, streets: [emptyGrid(), emptyGrid(), emptyGrid()] },
    payoff: { kind: 'rake-free' }, ...overrides,
  };
}

function apply(game: PostflopGameSpec, additions: ReturnType<typeof selectAdaptiveSizes>['additions']): PostflopGameSpec {
  const next = structuredClone(game);
  const grid = next.betting.streets[next.board.length - 3];
  for (const size of additions) gridSizes(grid, size).push({ kind: 'pot', basisPoints: size.basisPoints });
  return next;
}

function legalWagers(game: PostflopGameSpec, path: string[] = []): number[] {
  const raw = wasm.postflop_request(JSON.stringify({ schemaVersion: 1, op: 'replay', game,
    events: path.map(id => ({ kind: 'action', id })) }));
  const reply = JSON.parse(raw) as CoreReply;
  if (!reply.ok) throw new Error(`${reply.error.code}: ${reply.error.message}`);
  return reply.result.actions.flatMap(action => action.target === null ? [] : [action.target]);
}

describe('adaptive sizing', () => {
  beforeAll(() => { wasm.initSync({ module: readFileSync('lib/postflop/pkg/postflop_core_bg.wasm') }); });

  it('screens many opening sizes and prioritizes a distinct overbet for both deep flop seats', () => {
    const game = study();
    game.betting.streets[0].bets = [[{ kind: 'to', chips: 1000 }], [{ kind: 'pot', basisPoints: 5000 }]];
    const original = structuredClone(game);
    const shortlist = selectAdaptiveSizes(game);
    expect(shortlist).toMatchObject({ screenedCandidates: 58, selectedActions: 2 });
    expect(shortlist.legalCandidates).toBeGreaterThan(20);
    expect(shortlist.choices.map(choice => choice.reason)).toEqual(['overbet', 'overbet']);
    expect(shortlist.additions).toEqual([
      { actor: 0, kind: 'bet', basisPoints: 15_000 }, { actor: 1, kind: 'bet', basisPoints: 15_000 },
    ]);
    expect(selectAdaptiveSizes({ ...game, board: [22, 48, 37] })).toEqual(shortlist);
    expect(game).toEqual(original);
    const expanded = apply(game, shortlist.additions);
    expect(legalWagers(expanded)).toEqual([1000, 3000, 100_000]);
    expect(legalWagers(expanded, ['check'])).toEqual([1000, 3000, 100_000]);
  });

  it('adds one opening bet and one raise per seat and builds responses after new bets', () => {
    const game = study({ board: [48, 37, 22, 0, 8], potBeforeStreet: 20_000, stacks: [85_000, 85_000] });
    game.betting.maxRaises = 1;
    const shortlist = selectAdaptiveSizes(game);
    expect(shortlist.screenedCandidates).toBe(116);
    expect(shortlist.selectedActions).toBe(4);
    expect(shortlist.additions).toEqual([
      { actor: 0, kind: 'bet', basisPoints: 6667 }, { actor: 1, kind: 'bet', basisPoints: 6667 },
      { actor: 0, kind: 'raise', basisPoints: 5000 }, { actor: 1, kind: 'raise', basisPoints: 5000 },
    ]);
    const expanded = apply(game, shortlist.additions);
    expect(legalWagers(expanded)).toEqual([13_334, 85_000]);
    expect(legalWagers(expanded, ['wager:13334'])).toEqual([36_668, 85_000]);
    expect(legalWagers(expanded, ['check', 'wager:13334'])).toEqual([36_668, 85_000]);
  });

  it('reconstructs the same adaptive reference for small bets and raises without reselecting sizes', () => {
    const game = study({ potBeforeStreet: 20_000, stacks: [85_000, 85_000] });
    game.betting.maxRaises = 1;
    game.betting.includeAllIn = false;
    game.betting.streets[0].bets = [[{ kind: 'pot', basisPoints: 10_000 }], [{ kind: 'pot', basisPoints: 10_000 }]];
    const source = structuredClone(game);
    const { game: reference, additions, screenedCandidates } = buildAdaptiveGame(game);
    expect(screenedCandidates).toBe(116);
    expect(additions).toEqual([
      { actor: 0, kind: 'bet', basisPoints: 2500 }, { actor: 1, kind: 'bet', basisPoints: 2500 },
      { actor: 0, kind: 'raise', basisPoints: 5000 }, { actor: 1, kind: 'raise', basisPoints: 5000 },
    ]);
    expect(referenceExpansionFits(game, additions)).toBe(false);
    expect(referenceExpansionFits(game, additions, true)).toBe(true);
    expect(applyExpansionBatch(game, additions, true)).toEqual(reference);
    expect(legalWagers(reference)).toEqual([5000, 20_000]);
    expect(legalWagers(reference, ['wager:5000'])).toEqual([20_000]);
    expect(legalWagers(reference, ['check', 'wager:20000'])).toEqual([50_000]);
    expect(reference.betting.streets.slice(1)).toEqual(source.betting.streets.slice(1));
    expect(game).toEqual(source);
  });

  it('uses the pot after calling and honors the remaining raise cap', () => {
    const game = study({ potBeforeStreet: 20_000, streetBets: [1000, 6000], stacks: [50_000, 45_000],
      acted: [false, true], lastFullRaise: 5000, raises: 1 });
    game.betting.maxRaises = 2;
    const shortlist = selectAdaptiveSizes(game);
    expect(shortlist.additions).toEqual([{ actor: 0, kind: 'raise', basisPoints: 5000 }]);
    expect(legalWagers(apply(game, shortlist.additions))).toEqual([22_000, 51_000]);
    game.betting.maxRaises = 1;
    expect(selectAdaptiveSizes(game).additions).toEqual([]);
  });

  it('drops chip-rounding aliases, under-minimum sizes and implicit shoves', () => {
    const game = study({ potBeforeStreet: 3, stacks: [3, 3], lastFullRaise: 1 });
    game.betting.minBet = 1;
    game.betting.includeAllIn = false;
    game.betting.streets[0].bets = [[{ kind: 'to', chips: 1 }], [{ kind: 'to', chips: 1 }]];
    const shortlist = selectAdaptiveSizes(game, 2);
    expect(shortlist).toMatchObject({ screenedCandidates: 58, legalCandidates: 2, selectedActions: 2 });
    expect(legalWagers(apply(game, shortlist.additions))).toEqual([1, 2]);
    game.betting.minBet = game.lastFullRaise = 2;
    game.stacks = [2, 2];
    expect(selectAdaptiveSizes(game)).toMatchObject({ screenedCandidates: 58, legalCandidates: 0, additions: [] });
    game.betting.includeAllIn = true;
    expect(selectAdaptiveSizes(game).additions).toEqual([]);
  });

  it('preserves full configured menus and caps additions for every seat and kind', () => {
    const game = study({ potBeforeStreet: 20_000 });
    game.betting.maxRaises = 1;
    const configured = game.betting.streets[0];
    configured.bets = [[{ kind: 'to', chips: 3000 }, { kind: 'to', chips: 6000 }, { kind: 'to', chips: 9000 }],
      [{ kind: 'pot', basisPoints: 2500 }, { kind: 'pot', basisPoints: 6500 }]];
    const { additions } = selectAdaptiveSizes(game, 20);
    const revised = apply(game, additions).betting.streets[0];
    expect(revised.bets[0]).toEqual(configured.bets[0]);
    expect(revised.bets[1]).toHaveLength(3);
    expect(revised.bets[1].slice(0, 2)).toEqual(configured.bets[1]);
    for (const raises of revised.raises) expect(raises).toHaveLength(2);
    expect(selectAdaptiveSizes(game, 0).additions).toEqual([]);
  });
});
