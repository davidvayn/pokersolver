import { describe, expect, it } from 'vitest';
import { comboKey, parseCard } from '@/lib/cards';
import { cardsForCombo, LiveRanges, sampleWeighted } from './live-ranges';
import { testGame, testView } from './test-support';
import type { LiveWeight } from './live-types';
import type { PostflopGameSpec, RiverView } from './types';

function key(cards: string): number {
  return comboKey(parseCard(cards.slice(0, 2)), parseCard(cards.slice(2)));
}

const aces = key('AsAh');
const kings = key('KsKd');
const aceKing = key('AhKc');
const queenJack = key('QsJs');
const kingTen = key('KdTs');

function game(): PostflopGameSpec {
  return {
    ...testGame([0, 5, 10]),
    ranges: [
      [{ comboKey: aces, weight: 1 }, { comboKey: kings, weight: 3 }, { comboKey: key('As2c'), weight: 10 }],
      [{ comboKey: aceKing, weight: 4 }, { comboKey: queenJack, weight: 2 }, { comboKey: kingTen, weight: 1 }, { comboKey: key('7s7c'), weight: 0 }],
    ],
  };
}

function actionView(spec: PostflopGameSpec, seat: 0 | 1, frequencies: Array<[number, number]>, board = spec.board): RiverView {
  const view = testView(spec);
  return {
    ...view,
    state: { ...view.state, board, toAct: seat },
    actions: [{ id: 'check', kind: 'check', target: null, allIn: false }, { id: 'wager:1000', kind: 'bet', target: 1000, allIn: false }],
    rows: frequencies.map(([comboKey, frequency]) => ({
      comboKey, probabilities: [frequency, 1 - frequency], posteriorWeight: 0, actionEvBb: [0, 0], policyEvBb: 0,
    })),
  };
}

function expectWeights(range: LiveWeight[], expected: Array<[number, number]>): void {
  const weights = new Map(range.map(row => [row.comboKey, row.weight]));
  expect(weights.size).toBe(expected.length);
  for (const [combo, weight] of expected) expect(weights.get(combo)).toBeCloseTo(weight, 10);
}

describe('live range beliefs', () => {
  it('decodes every canonical combo, preserving the exact suits', () => {
    for (let key = 0; key < 1326; key++) {
      const [high, low] = cardsForCombo(key);
      expect(high).toBeGreaterThan(low);
      expect(comboKey(high, low)).toBe(key);
    }
    expect(cardsForCombo(aces)).toEqual([parseCard('As'), parseCard('Ah')]);
    expect(() => cardsForCombo(1326)).toThrow('Invalid combo key');
  });

  it('combines the private reaches, public actions, and exact public and private blockers', () => {
    const spec = game();
    const ranges = new LiveRanges(spec);
    const [rootOop, rootIp] = ranges.publicRanges();
    expectWeights(rootOop, [[aces, 3 / 21], [kings, 18 / 21]]);
    expectWeights(rootIp, [[aceKing, 12 / 21], [queenJack, 8 / 21], [kingTen, 1 / 21]]);

    ranges.observe(actionView(spec, 0, [[aces, 0.75], [kings, 0.25]]), 'check');
    const [afterCheckOop, afterCheckIp] = ranges.publicRanges();
    expectWeights(afterCheckOop, [[aces, 1 / 3], [kings, 2 / 3]]);
    expectWeights(afterCheckIp, [[aceKing, 4 / 9], [queenJack, 4 / 9], [kingTen, 1 / 9]]);

    const turn = parseCard('Kc');
    ranges.dealCard(turn);
    const [afterCardOop, afterCardIp] = ranges.publicRanges();
    expectWeights(afterCardOop, [[aces, 3 / 5], [kings, 2 / 5]]);
    expectWeights(afterCardIp, [[queenJack, 4 / 5], [kingTen, 1 / 5]]);
    expect(ranges.opponentRange(1, aceKing)).toEqual([]);

    const view = actionView(spec, 1, [[queenJack, 0.25], [kingTen, 1]], [...spec.board, turn]);
    ranges.observe(view, 'check');
    const [afterIpOop, afterIpIp] = ranges.publicRanges();
    expectWeights(afterIpOop, [[aces, 3 / 4], [kings, 1 / 4]]);
    expectWeights(afterIpIp, [[queenJack, 1 / 2], [kingTen, 1 / 2]]);
    expectWeights(ranges.opponentRange(0, aces), [[queenJack, 1 / 3], [kingTen, 2 / 3]]);
    expectWeights(ranges.opponentRange(0, kings), [[queenJack, 1]]);
  });

  it('samples a compatible joint deal or conditions it on a selected seat and hand', () => {
    const ranges = new LiveRanges(game());
    const rolls = [0.9, 0.8, 0.8, 0.5];
    const random = () => rolls.shift()!;
    expect(ranges.sample(random)).toEqual([aces, kingTen]);
    expect(ranges.sample(random, 1)).toEqual([kings, aceKing]);
    expect(ranges.sample(() => 0.8, 0, aces)).toEqual([aces, kingTen]);
    expect(ranges.sample(() => 0.9, 1, queenJack)).toEqual([aces, queenJack]);
    expect(ranges.sample(() => 0, 1, aceKing)).toEqual([kings, aceKing]);
    expect(() => ranges.sample(() => 0, 0, key('As2c'))).toThrow('no compatible reach');
  });

  it('keeps counterfactual opponent beliefs when the hero took a zero-frequency action', () => {
    const spec = game();
    const ranges = new LiveRanges(spec);
    ranges.observe(actionView(spec, 0, [[aces, 0], [kings, 1]]), 'check');
    expectWeights(ranges.publicRanges()[0], [[kings, 1]]);
    expectWeights(ranges.publicRanges()[1], [[aceKing, 2 / 3], [queenJack, 1 / 3]]);
    expectWeights(ranges.opponentRange(0, aces), [[queenJack, 2 / 3], [kingTen, 1 / 3]]);
    expect(() => ranges.sample(() => 0, 0, aces)).toThrow('no compatible reach');

    ranges.observe(actionView(spec, 1, [[aceKing, 0], [queenJack, 0], [kingTen, 1]]), 'check');
    expect(ranges.publicRanges()).toEqual([[], []]);
    expect(() => ranges.sample(() => 0)).toThrow('No compatible private deal');
    expectWeights(ranges.opponentRange(0, aces), [[kingTen, 1]]);
  });

  it('retains relative weights when the only compatible reach repeatedly underflows in linear space', () => {
    const otherAces = key('AsAd');
    const blocked = key('AsKc');
    const spec = game();
    spec.ranges = [
      [{ comboKey: aces, weight: 1 }, { comboKey: otherAces, weight: 3 }],
      [{ comboKey: blocked, weight: 1 }, { comboKey: queenJack, weight: 1 }, { comboKey: kingTen, weight: 1 }],
    ];
    const ranges = new LiveRanges(spec);
    const view = actionView(spec, 1, [[blocked, 1], [queenJack, 1e-200], [kingTen, 2e-200]]);
    for (let event = 0; event < 16; event++) ranges.observe(view, 'check');
    const ratio = 2 ** 16;
    const [oop, ip] = ranges.publicRanges();
    expectWeights(oop, [[aces, 1 / 4], [otherAces, 3 / 4]]);
    expectWeights(ip, [[queenJack, 1 / (1 + ratio)], [kingTen, ratio / (1 + ratio)]]);
    expectWeights(ranges.opponentRange(0, aces), [[queenJack, 1 / (1 + ratio)], [kingTen, ratio / (1 + ratio)]]);
    expect(ranges.sample(() => 0.5, 0, aces)).toEqual([aces, kingTen]);
  });

  it('does not partially update reach when an action row is incomplete', () => {
    const spec = game();
    const ranges = new LiveRanges(spec);
    const original = ranges.publicRanges();
    const view = actionView(spec, 0, [[kings, 0.2]]);
    expect(() => ranges.observe(view, 'check')).toThrow('invalid live action frequency');
    expect(ranges.publicRanges()).toEqual(original);
    expect(() => ranges.dealCard(spec.board[0])).toThrow('Invalid public card');
    expect(ranges.publicRanges()).toEqual(original);
  });
});

describe('weighted action sampling', () => {
  it('handles finite weight scales and only returns positive bins', () => {
    expect(sampleWeighted([0, Number.MIN_VALUE, Number.MIN_VALUE], () => 0)).toBe(1);
    expect(sampleWeighted([Number.MAX_VALUE, Number.MAX_VALUE, 0], () => 0.75)).toBe(1);
    expect(sampleWeighted([0.2, 0, 0.3, 0], () => 1 - Number.EPSILON / 2)).toBe(2);
    expect(() => sampleWeighted([0, 0], () => 0)).toThrow('No positive weight');
    expect(() => sampleWeighted([1, 1], () => 1)).toThrow('Invalid RNG');
  });
});
