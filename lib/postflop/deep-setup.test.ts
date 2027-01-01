import { describe, expect, it } from 'vitest';
import { cardToStr, parseBoard } from '@/lib/cards';
import { deepFlop } from '@/lib/preflop/deep';
import { observedAction } from './deep-setup-model';
import { buildDeepSetup, type DeepSetupInput } from './deep-setup';
import { cardsForCombo, LiveRanges } from './live-ranges';
import { riverGame } from './study';

const input = { depth: 100, line: 'single', board: 'Ac Jd 7h', support: 32, seed: 1 } satisfies DeepSetupInput;

describe('deep heads-up flop setup', () => {
  it.each([
    { depth: 100, line: 'single', pot: 5, stack: 97.5 },
    { depth: 100, line: 'threeBet', pot: 20, stack: 90 },
    { depth: 200, line: 'fourBet', pot: 50, stack: 175 },
    { depth: 200, line: 'fiveBet', pot: 120, stack: 140 },
  ] as const)('models the $depth BB $line entry with its actual pot and stack behind', ({ depth, line, pot, stack }) => {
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
  });

  it('keeps the exact board-legal weighted ranges in full support', () => {
    const { ranges } = deepFlop(input.depth, input.line);
    const { game, metadata } = buildDeepSetup({ ...input, support: 'full' });
    for (const [seat, range] of ranges.entries()) {
      const expected = [...range]
        .filter(([key, weight]) => weight > 0 && cardsForCombo(key).every(card => !game.board.includes(card)))
        .sort(([a], [b]) => a - b)
        .map(([comboKey, weight]) => ({ comboKey, weight }));
      expect(game.ranges[seat]).toEqual(expected);
      expect(metadata.availableCombos[seat]).toBe(expected.length);
      expect(metadata.usedCombos[seat]).toBe(expected.length);
      expect(metadata.retainedWeightFraction[seat]).toBeCloseTo(1);
    }
  });

  it('produces reproducible weighted samples and reports the original selected weight', () => {
    const { ranges } = deepFlop(input.depth, input.line);
    const selected = buildDeepSetup(input);
    const { game, metadata } = selected;
    expect(buildDeepSetup(input)).toEqual(selected);
    expect(buildDeepSetup({ ...input, seed: 19 }).game.ranges).not.toEqual(game.ranges);
    for (const [seat, range] of ranges.entries()) {
      const sampled = game.ranges[seat];
      const available = [...range].filter(([key, weight]) => weight > 0 && cardsForCombo(key).every(card => !game.board.includes(card)));
      const total = available.reduce((sum, [, weight]) => sum + weight, 0);
      const retained = sampled.reduce((sum, row) => sum + range.get(row.comboKey)!, 0);
      expect(sampled).toHaveLength(Math.min(input.support, available.length));
      expect(metadata.usedCombos[seat]).toBe(sampled.length);
      expect(metadata.retainedWeightFraction[seat]).toBeCloseTo(retained / total);
      expect(sampled.every(({ weight }) => weight > 0 && weight <= 1)).toBe(true);
    }
  });

  it.each([0, 1] as const)('keeps a requested seat %s combo omitted by the unconditioned sample', seat => {
    const { game } = buildDeepSetup({ ...input, support: 'full' });
    const unconditioned = new Set(buildDeepSetup(input).game.ranges[seat].map(row => row.comboKey));
    const fullRanges = new LiveRanges(game);
    const { comboKey } = game.ranges[seat].find(row => !unconditioned.has(row.comboKey) && fullRanges.opponentRange(seat, row.comboKey).length > 0)!;
    const cards = cardsForCombo(comboKey).map(cardToStr).join(' ');
    const selected = buildDeepSetup({ ...input, hero: { seat, cards } });
    expect(selected.hero).toEqual({ seat, comboKey });
    expect(selected.game.ranges[seat].some(row => row.comboKey === comboKey)).toBe(true);
    expect(new LiveRanges(selected.game).opponentRange(seat, comboKey).length).toBeGreaterThan(0);
  });

  it('describes invalid flop, exact combo and seed inputs', () => {
    expect(() => buildDeepSetup({ ...input, board: 'Ac Ac 7h' })).toThrow(/3 distinct cards/);
    expect(() => buildDeepSetup({ ...input, hero: { seat: 0, cards: 'Ac Ks' } })).toThrow(/flop blocks/);
    expect(() => buildDeepSetup({ ...input, hero: { seat: 0, cards: 'Ks Ks' } })).toThrow(/2 distinct cards/);
    expect(() => buildDeepSetup({ ...input, seed: 2 ** 32 })).toThrow(/whole-number seed/);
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
    const full = { ...input, support: 'full' } as const;
    const seat = 0;
    expect(observedAction(full.line, seat)).toMatchObject({ decision: 'vsOpen', action: 'call' });
    const evidence = { depth: full.depth, decision: 'vsOpen', action: 'call', taken: 1000, opportunities: 1000 } as const;
    const baseline = buildDeepSetup(full);
    const adjusted = buildDeepSetup({ ...full, opponent: { seat, evidence } });
    expect(adjusted.metadata.adjustment).toMatchObject({ seat, evidence, status: 'wider' });
    expect(adjusted.game).toEqual({ ...baseline.game, ranges: [adjusted.game.ranges[seat], baseline.game.ranges[1]] });
    expect(adjusted.game.ranges[seat]).not.toEqual(baseline.game.ranges[seat]);
  });

  it('records an assumed opponent preset separately from measured evidence', () => {
    const evidence = { profile: 'loosePassive' } as const;
    const baseline = buildDeepSetup({ ...input, support: 'full' });
    const adjusted = buildDeepSetup({ ...input, support: 'full', opponent: { seat: 0, evidence } });
    expect(adjusted.metadata.adjustment).toMatchObject({ seat: 0, evidence, status: 'wider', evidenceLowerBound: null });
    expect(adjusted.game.ranges[0]).not.toEqual(baseline.game.ranges[0]);
    expect(adjusted.game.ranges[1]).toEqual(baseline.game.ranges[1]);
  });

  it('rejects an exact hero combo on the opponent seat', () => {
    const evidence = { depth: input.depth, decision: 'vsOpen', action: 'call', taken: 1000, opportunities: 1000 } as const;
    expect(() => buildDeepSetup({ ...input, hero: { seat: 0, cards: 'As Kh' }, opponent: { seat: 0, evidence } })).toThrow(/different seats/);
  });
});
