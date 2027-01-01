import { describe, expect, it } from 'vitest';
import { comboKey, comboLabelToCombos } from '@/lib/cards';
import { adaptedDeepFlop, opponentAction } from './adaptive-deep';
import type { DeepOpponentEvidence, DeepOpponentSeat } from './adaptive-deep';
import { deepFlop, deepPolicy } from './deep';
import type { DeepDepth, DeepLine } from './deep';

function observed(depth: DeepDepth, line: DeepLine, seat: DeepOpponentSeat, taken: number, opportunities: number): DeepOpponentEvidence {
  return { depth, ...opponentAction(line, seat), taken, opportunities };
}

describe('opponent preflop range adjustment', () => {
  it('finds the last action each opponent took in the selected preflop line', () => {
    const lines = {
      single: ['vsOpen:call', 'open:raise'],
      threeBet: ['vsOpen:raise', 'vsThreeBet:call'],
      fourBet: ['vsFourBet:call', 'vsThreeBet:raise'],
      fiveBet: ['vsFourBet:raise', 'vsFiveBet:call'],
    } as const;
    for (const line of Object.keys(lines) as DeepLine[]) {
      for (const seat of [0, 1] as const) {
        const { decision, action } = opponentAction(line, seat);
        expect(`${decision}:${action}`).toBe(lines[line][seat]);
      }
    }
  });

  it('preserves the baseline for absent, sparse, inconclusive and tighter observations', () => {
    const baseline = deepFlop(100, 'single');
    const observations = [
      undefined,
      observed(100, 'single', 1, 49, 49),
      observed(100, 'single', 1, 37, 50),
      observed(100, 'single', 1, 0, 100),
    ];
    for (const evidence of observations) {
      const { adjustment, ...flop } = adaptedDeepFlop(100, 'single', 1, evidence);
      expect(adjustment.status).toBe('baseline');
      expect(adjustment.appliedRate).toBe(adjustment.baselineRate);
      expect(flop).toEqual(baseline);
    }
  });

  it('checks the full decision identity and validates observation counts', () => {
    const evidence = observed(100, 'threeBet', 0, 90, 100);
    for (const mismatch of [
      { ...evidence, depth: 200 }, { ...evidence, decision: 'vsThreeBet' }, { ...evidence, action: 'call' },
    ] as const) {
      expect(() => adaptedDeepFlop(100, 'threeBet', 0, mismatch)).toThrow('must match');
    }
    for (const counts of [{ taken: 101 }, { taken: -1 }, { opportunities: 99.5 }, { opportunities: -100 }]) {
      expect(() => adaptedDeepFlop(100, 'threeBet', 0, { ...evidence, ...counts })).toThrow('whole-number');
    }
  });

  it('uses the one-sided Wilson bound and caps the increase at 10 points', () => {
    const moderate = adaptedDeepFlop(100, 'single', 1, observed(100, 'single', 1, 92, 100));
    expect(moderate.adjustment.status).toBe('wider');
    expect(moderate.adjustment.evidenceLowerBound).toBeCloseTo(0.86353523, 8);
    expect(moderate.adjustment.appliedRate).toBeCloseTo(moderate.adjustment.evidenceLowerBound!, 12);

    const strong = adaptedDeepFlop(100, 'single', 1, observed(100, 'single', 1, 100, 100));
    expect(strong.adjustment.status).toBe('wider');
    expect(strong.adjustment.evidenceLowerBound).toBeCloseTo(0.97366, 4);
    expect(strong.adjustment.appliedRate - strong.adjustment.baselineRate).toBeCloseTo(0.10, 12);
  });

  it('widens a raise using predecision mass, keeps the later caller fixed, and stops at the lowest-loss frontier', () => {
    const depth = 200;
    const line = 'fiveBet';
    const baseline = deepFlop(depth, line);
    const adapted = adaptedDeepFlop(depth, line, 0, { profile: 'lag' });
    expect(adapted.ranges[1]).toEqual(baseline.ranges[1]);
    expect(adapted.potBb).toBe(baseline.potBb);
    expect(adapted.stackBb).toBe(baseline.stackBb);
    expect(adapted).toEqual(adaptedDeepFlop(depth, line, 0, { profile: 'lag' }));

    const { chart, dealMass, actionLossBb } = deepPolicy(depth, 'vsFourBet');
    const action = chart.actions.indexOf('raise');
    expect(actionLossBb).toBeDefined();
    expect(adapted.adjustment.baselineRate).toBe(chart.summary[action]);
    const frontier = [];
    let rate = 0;
    let zeroPriorClasses = 0;
    for (const label of Object.keys(chart.reach)) {
      const keys = comboLabelToCombos(label).map(([a, b]) => comboKey(a, b));
      const reach = chart.reach[label];
      if (reach === 0) {
        zeroPriorClasses++;
        expect(keys.every(key => !adapted.ranges[0].has(key))).toBe(true);
        continue;
      }
      const oldWeight = baseline.ranges[0].get(keys[0]) ?? 0;
      const newWeight = adapted.ranges[0].get(keys[0]) ?? 0;
      expect(keys.every(key => (adapted.ranges[0].get(key) ?? 0) === newWeight)).toBe(true);
      expect(newWeight).toBeGreaterThanOrEqual(oldWeight);
      expect(newWeight).toBeLessThanOrEqual(reach);
      rate += dealMass[label] * (newWeight / reach);
      if (oldWeight < reach) frontier.push({ loss: actionLossBb![label][action], label, oldWeight, newWeight, reach });
    }
    expect(zeroPriorClasses).toBeGreaterThan(0);
    expect(rate).toBeCloseTo(adapted.adjustment.appliedRate, 12);
    frontier.sort((a, b) => a.loss - b.loss || (a.label < b.label ? -1 : 1));
    const boundary = frontier.findIndex(row => row.newWeight < row.reach);
    expect(boundary).toBeGreaterThanOrEqual(0);
    expect(frontier[boundary].newWeight).toBeGreaterThan(frontier[boundary].oldWeight);
    expect(frontier.slice(boundary + 1).every(row => row.newWeight === row.oldWeight)).toBe(true);
  });

  it('applies the preset rates as assumptions specific to the selected action', () => {
    const presets = [
      { profile: 'lag', line: 'single', seat: 1, increase: 0.10 },
      { profile: 'lag', line: 'single', seat: 0, increase: 0.05 },
      { profile: 'loosePassive', line: 'single', seat: 1, increase: 0.05 },
      { profile: 'loosePassive', line: 'single', seat: 0, increase: 0.10 },
      { profile: 'loosePassive', line: 'threeBet', seat: 0, increase: 0 },
    ] as const;
    for (const { profile, line, seat, increase } of presets) {
      const { adjustment, ranges } = adaptedDeepFlop(100, line, seat, { profile });
      expect(adjustment.evidenceLowerBound).toBeNull();
      expect(adjustment.status).toBe(increase > 0 ? 'wider' : 'baseline');
      expect(adjustment.appliedRate).toBeCloseTo(adjustment.baselineRate + increase, 12);
      const baseline = deepFlop(100, line);
      expect(ranges[1 - seat]).toEqual(baseline.ranges[1 - seat]);
      if (increase === 0) expect(ranges[seat]).toEqual(baseline.ranges[seat]);
    }
  });
});
