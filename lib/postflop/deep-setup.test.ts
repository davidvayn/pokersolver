import { describe, expect, it } from 'vitest';
import { cardToStr, comboKey, parseBoard, parseCard, parseRange, type Range } from '@/lib/cards';
import { adaptedDeepFlop } from '@/lib/preflop/adaptive-deep';
import { deepFlop } from '@/lib/preflop/deep';
import { exactDeepRangeText, observedAction } from './deep-setup-model';
import { buildDeepSetup, type DeepSetupInput, type DeepSetupResult } from './deep-setup';
import { cardsForCombo, LiveRanges } from './live-ranges';
import { exactRange, riverGame } from './study';

const input = { depth: 100, line: 'single', board: 'Ac Jd 7h' } satisfies DeepSetupInput;

function exactUnblocked(range: Range, board: number[]) {
  return [...range]
    .filter(([key, weight]) => weight > 0 && cardsForCombo(key).every(card => !board.includes(card)))
    .sort(([a], [b]) => a - b)
    .map(([comboKey, weight]) => ({ comboKey, weight }));
}

function sortedRanges(game: DeepSetupResult['game']) {
  return game.ranges.map(range => [...range].sort((a, b) => a.comboKey - b.comboKey));
}

describe('deep heads-up flop setup', () => {
  it.each([
    { depth: 100, line: 'single', pot: 5, stack: 97.5 },
    { depth: 100, line: 'threeBet', pot: 20, stack: 90 },
    { depth: 100, line: 'fourBet', pot: 50, stack: 75 },
    { depth: 100, line: 'fiveBet', pot: 120, stack: 40 },
    { depth: 200, line: 'single', pot: 5, stack: 197.5 },
    { depth: 200, line: 'threeBet', pot: 20, stack: 190 },
    { depth: 200, line: 'fourBet', pot: 50, stack: 175 },
    { depth: 200, line: 'fiveBet', pot: 120, stack: 140 },
  ] as const)('preserves the weighted ranges, pot and stack for $depth BB $line', ({ depth, line, pot, stack }) => {
    const { draft, game, metadata } = buildDeepSetup({ ...input, depth, line });
    expect(game).toEqual(riverGame(draft));
    expect(game).toMatchObject({
      board: parseBoard(input.board), potBeforeStreet: pot * 1000, stacks: [stack * 1000, stack * 1000],
      toAct: 0, streetBets: [0, 0], acted: [false, false], payoff: { kind: 'rake-free' },
      betting: { maxRaises: 0, includeAllIn: true },
    });
    expect(game.betting.streets).toEqual([3300, 5000, 7500].map(basisPoints => {
      const size = { kind: 'pot', basisPoints };
      return { bets: [[size], [size]], raises: [[], []] };
    }));
    expect(metadata).toMatchObject({ depth, line, potBb: pot, stackBb: stack });
    expect(metadata).not.toHaveProperty('expanded');

    const expected = deepFlop(depth, line).ranges.map(range => exactUnblocked(range, game.board));
    expect(sortedRanges(game)).toEqual(expected);
    const counts = expected.map(range => range.length);
    expect(metadata.availableCombos).toEqual(counts);
    expect(metadata.usedCombos).toEqual(counts);
  });

  it.each([
    [100, 'single'], [100, 'threeBet'], [100, 'fourBet'], [100, 'fiveBet'],
    [200, 'single'], [200, 'threeBet'], [200, 'fourBet'], [200, 'fiveBet'],
  ] as const)('round-trips the expanded %s BB %s game with every original weight', (depth, line) => {
    const request = { ...input, depth, line };
    const narrow = buildDeepSetup(request);
    const expanded = buildDeepSetup({ ...request, expanded: true });
    expect(expanded.metadata).toEqual({ ...narrow.metadata, expanded: true });
    expect(expanded.game).toEqual(riverGame(expanded.draft));
    expect(expanded.draft.maxRaises).toBe('1');
    expect(expanded.game.betting.maxRaises).toBe(1);
    expect({ ...expanded.game, betting: narrow.game.betting }).toEqual(narrow.game);
    if (line === 'single') {
      const shove = `${narrow.metadata.stackBb}bb`;
      expect(expanded.draft.allIn).toBe(false);
      for (const key of ['flopOopBet', 'flopIpBet', 'flopOopRaise', 'flopIpRaise', 'turnOopBet', 'turnIpBet', 'oopBet', 'ipBet'] as const) {
        expect(expanded.draft[key].split(',')).toContain(shove);
      }
    }
  });

  it('retains the narrow v2 setup when expansion is explicitly disabled', () => {
    expect(buildDeepSetup({ ...input, expanded: false })).toEqual(buildDeepSetup(input));
  });

  it('preserves the opponent-adjusted ranges and pinned combo in the expanded game', () => {
    const request = {
      ...input,
      opponent: { seat: 0, evidence: { profile: 'loosePassive' } },
      hero: { seat: 1, cards: 'As Kd' },
    } as const;
    const narrow = buildDeepSetup(request);
    const expanded = buildDeepSetup({ ...request, expanded: true });
    expect(expanded.metadata.adjustment?.status).toBe('wider');
    expect(expanded.metadata).toEqual({ ...narrow.metadata, expanded: true });
    expect(expanded.hero).toEqual(narrow.hero);
    expect(expanded.game.ranges).toEqual(narrow.game.ranges);
    expect(expanded.game).toEqual(riverGame(expanded.draft));
  });

  it('rejects a malformed betting mode', () => {
    expect(() => buildDeepSetup({ ...input, expanded: 'true' } as unknown as DeepSetupInput)).toThrow(/Invalid preflop betting mode/);
  });

  it('keeps the exact board-legal weights when the flop changes', () => {
    const { ranges } = deepFlop(input.depth, input.line);
    const { game } = buildDeepSetup({ ...input, board: 'As Ah 2s' });
    expect(sortedRanges(game)).toEqual(ranges.map(range => exactUnblocked(range, game.board)));
    expect(game.ranges[1].length).toBeGreaterThan(256);
  });

  it('compresses only complete classes with identical weights', () => {
    const weights = parseRange('AKs:0.31,QQ:0.5,JTo:0.7,99:0.3,65s:0.25,As2d:5e-31');
    weights.delete(comboKey(parseCard('9d'), parseCard('9c')));
    weights.set(comboKey(parseCard('6h'), parseCard('5h')), 0.25000000000000006);

    const text = exactDeepRangeText(weights);
    const labels = text.split(',').map(token => token.split(':')[0]);
    expect(labels).toEqual(expect.arrayContaining(['AKs', 'QQ', 'JTo', '9h9c', '6h5h']));
    expect(labels).not.toContain('99');
    expect(labels).not.toContain('65s');
    expect(new Map(exactRange(text).map(({ comboKey, weight }) => [comboKey, weight]))).toEqual(weights);
    expect(exactDeepRangeText(new Map([...weights].reverse()))).toBe(text);
  });

  it.each([0, 1] as const)('pins the exact combo for seat %s while preserving both full ranges', seat => {
    const { game } = buildDeepSetup(input);
    const fullRanges = new LiveRanges(game);
    const { comboKey } = game.ranges[seat].find(row => row.weight < 1 && fullRanges.opponentRange(seat, row.comboKey).length > 0)!;
    const cards = cardsForCombo(comboKey).map(cardToStr).join(' ');
    const pinned = buildDeepSetup({ ...input, hero: { seat, cards } });
    expect(pinned.hero).toEqual({ seat, comboKey });
    expect(pinned.game).toEqual(game);
    expect(new LiveRanges(pinned.game).opponentRange(seat, comboKey).length).toBeGreaterThan(0);
  });

  it('describes invalid flop and exact combo inputs', () => {
    expect(() => buildDeepSetup({ ...input, board: 'Ac Ac 7h' })).toThrow(/3 distinct cards/);
    expect(() => buildDeepSetup({ ...input, hero: { seat: 0, cards: 'Ac Ks' } })).toThrow(/flop blocks/);
    expect(() => buildDeepSetup({ ...input, hero: { seat: 0, cards: 'Ks Ks' } })).toThrow(/2 distinct cards/);
  });

  it.each([{ support: 32, seed: 1 }, { support: 'full' }, { seed: 1 }])('rejects legacy range sampling fields (%j)', sampling => {
    const request = { ...input, ...sampling };
    expect(() => buildDeepSetup(request)).toThrow(/Refresh the preflop setup/);
  });

  it('preserves the exact baseline game when the observed action has insufficient evidence', () => {
    const baseline = buildDeepSetup(input);
    const evidence = { depth: input.depth, decision: 'vsOpen', action: 'call', taken: 1, opportunities: 1 } as const;
    const supplied = buildDeepSetup({ ...input, opponent: { seat: 0, evidence } });
    expect(baseline.metadata).not.toHaveProperty('adjustment');
    expect(supplied.metadata.adjustment).toMatchObject({ seat: 0, evidence, status: 'baseline' });
    expect(supplied.game).toEqual(baseline.game);
    expect(supplied.draft).toEqual(baseline.draft);
  });

  it('applies strong evidence only to the selected opponent seat', () => {
    const seat = 0;
    expect(observedAction(input.line, seat)).toMatchObject({ decision: 'vsOpen', action: 'call' });
    const evidence = { depth: input.depth, decision: 'vsOpen', action: 'call', taken: 1000, opportunities: 1000 } as const;
    const baseline = buildDeepSetup(input);
    const adjusted = buildDeepSetup({ ...input, opponent: { seat, evidence } });
    expect(adjusted.metadata.adjustment).toMatchObject({ seat, evidence, status: 'wider' });
    const expected = adaptedDeepFlop(input.depth, input.line, seat, evidence).ranges.map(range => exactUnblocked(range, adjusted.game.board));
    expect(sortedRanges(adjusted.game)).toEqual(expected);
    expect(adjusted.metadata.usedCombos).toEqual(expected.map(range => range.length));
    expect(adjusted.metadata.availableCombos).toEqual(adjusted.metadata.usedCombos);
    expect(adjusted.game.ranges[seat]).not.toEqual(baseline.game.ranges[seat]);
    expect(adjusted.game.ranges[1]).toEqual(baseline.game.ranges[1]);
  });

  it('records an assumed opponent preset separately from measured evidence', () => {
    const evidence = { profile: 'loosePassive' } as const;
    const baseline = buildDeepSetup(input);
    const adjusted = buildDeepSetup({ ...input, opponent: { seat: 0, evidence } });
    expect(adjusted.metadata.adjustment).toMatchObject({ seat: 0, evidence, status: 'wider', evidenceLowerBound: null });
    const expected = adaptedDeepFlop(input.depth, input.line, 0, evidence).ranges.map(range => exactUnblocked(range, adjusted.game.board));
    expect(sortedRanges(adjusted.game)).toEqual(expected);
    expect(adjusted.game.ranges[1]).toEqual(baseline.game.ranges[1]);
  });

  it('rejects an exact hero combo on the opponent seat', () => {
    const evidence = { depth: input.depth, decision: 'vsOpen', action: 'call', taken: 1000, opportunities: 1000 } as const;
    expect(() => buildDeepSetup({ ...input, hero: { seat: 0, cards: 'As Kh' }, opponent: { seat: 0, evidence } })).toThrow(/different seats/);
  });
});
