import { describe, expect, it } from 'vitest';
import { comboKey, comboLabelToCombos, handClassLabel } from '@/lib/cards';
import { DEEP_DECISIONS, deepFlop, deepPreflop } from './deep';
import type { DeepAction, DeepDecision, DeepDepth, DeepLine } from './deep';

const LABELS = Array.from({ length: 169 }, (_, i) => handClassLabel(Math.floor(i / 13), i % 13));
const DEPTHS = [100, 200] as const;

function frequency(depth: DeepDepth, decision: DeepDecision, action: DeepAction, label: string): number {
  const chart = deepPreflop(depth, decision);
  return chart.frequencies[label][chart.actions.indexOf(action)];
}

describe('deep heads-up preflop strategy', () => {
  it.each(DEPTHS)('covers all decisions and all 169 hand classes at %i BB', depth => {
    const sizes = [2.5, 10, 25, 60, depth, undefined];
    for (const [i, decision] of DEEP_DECISIONS.entries()) {
      const chart = deepPreflop(depth, decision);
      expect(chart.actor).toBe(i % 2);
      expect(chart.raiseToBb).toBe(sizes[i]);
      expect(new Set(Object.keys(chart.frequencies))).toEqual(new Set(LABELS));
      expect(chart.summary.reduce((total, value) => total + value, 0)).toBeCloseTo(1, 8);
      for (const label of LABELS) {
        const row = chart.frequencies[label];
        expect(row.every(value => Number.isFinite(value) && value >= 0 && value <= 1)).toBe(true);
        expect(row).toHaveLength(chart.actions.length);
        expect(row.reduce((total, value) => total + value, 0)).toBeCloseTo(1, 8);
        expect(chart.reach[label]).toBeGreaterThanOrEqual(0);
        expect(chart.reach[label]).toBeLessThanOrEqual(1);
      }
    }
  });

  it('uses depth-specific strategy rows', () => {
    for (const decision of DEEP_DECISIONS) {
      const rows100 = deepPreflop(100, decision).frequencies;
      const rows200 = deepPreflop(200, decision).frequencies;
      expect(LABELS.some(label => rows100[label].some((weight, i) => Math.abs(weight - rows200[label][i]) > 1e-4))).toBe(true);
    }
  });

  it.each(DEPTHS)('carries the product of each seat’s actions to all four %i BB flops', depth => {
    const lines = [
      { line: 'single', matched: 2.5 }, { line: 'threeBet', matched: 10 },
      { line: 'fourBet', matched: 25 }, { line: 'fiveBet', matched: 60 },
    ] as const;

    for (const { line, matched } of lines) {
      const { ranges, potBb, stackBb } = deepFlop(depth, line);
      expect(potBb).toBe(2 * matched);
      expect(stackBb).toBe(depth - matched);
      expect(ranges.every(range => range.size > 0)).toBe(true);
      for (const label of LABELS) {
        const freq = (decision: DeepDecision, action: DeepAction) => frequency(depth, decision, action, label);
        const open = freq('open', 'raise');
        const threeBet = freq('vsOpen', 'raise');
        const fourBet = freq('vsThreeBet', 'raise');
        const fiveBet = freq('vsFourBet', 'raise');
        const expected = {
          single: [freq('vsOpen', 'call'), open],
          threeBet: [threeBet, open * freq('vsThreeBet', 'call')],
          fourBet: [threeBet * freq('vsFourBet', 'call'), open * fourBet],
          fiveBet: [threeBet * fiveBet, open * fourBet * freq('vsFiveBet', 'call')],
        }[line];

        for (const [a, b] of comboLabelToCombos(label)) {
          const key = comboKey(a, b);
          expect(ranges.map(range => range.get(key) ?? 0)).toEqual(expected);
        }
      }
    }
  });

  it('conditions the chart aggregate on exact disjoint deals and the earlier actions', () => {
    const chart = deepPreflop(200, 'vsFourBet');
    const combos = LABELS.flatMap(label => comboLabelToCombos(label).map(cards => ({ cards, label })));
    const opponent = combos.map(({ cards, label }) => ({
      cards,
      weight: frequency(200, 'open', 'raise', label) * frequency(200, 'vsThreeBet', 'raise', label),
    }));
    let mass = 0;
    const actionMass = [0, 0, 0];
    for (const { cards: [a, b], label } of combos) {
      const bbWeight = frequency(200, 'vsOpen', 'raise', label);
      for (const { cards: [c, d], weight } of opponent) {
        if (a === c || a === d || b === c || b === d) continue;
        const dealWeight = bbWeight * weight;
        mass += dealWeight;
        for (let i = 0; i < actionMass.length; i++) actionMass[i] += dealWeight * chart.frequencies[label][i];
      }
    }
    expect(mass).toBeGreaterThan(0);
    actionMass.forEach((value, i) => expect(chart.summary[i]).toBeCloseTo(value / mass, 8));
  });

  it('rejects unsupported depths, decisions and flop lines', () => {
    expect(() => deepPreflop(20 as DeepDepth, 'open')).toThrow('Unsupported deep preflop depth');
    expect(() => deepFlop('100' as unknown as DeepDepth, 'single')).toThrow('Unsupported deep preflop depth');
    expect(() => deepPreflop(100, 'vsLimp' as DeepDecision)).toThrow('Unsupported deep preflop decision');
    expect(() => deepFlop(200, 'jam' as DeepLine)).toThrow('Unsupported deep preflop line');
    expect(() => deepFlop(100, '__proto__' as DeepLine)).toThrow('Unsupported deep preflop line');
  });
});
