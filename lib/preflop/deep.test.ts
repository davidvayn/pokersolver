import { describe, expect, it } from 'vitest';
import depth100 from '@/data/preflop/deep-100.json';
import depth200 from '@/data/preflop/deep-200.json';
import { comboKey, comboLabelToCombos, handClassLabel } from '@/lib/cards';
import { DEEP_DECISIONS, deepFlop, deepPolicy, deepPreflop, deepPreflopModel } from './deep';
import type { DeepAction, DeepDecision, DeepDepth, DeepLine } from './deep';

const LABELS = Array.from({ length: 169 }, (_, i) => handClassLabel(Math.floor(i / 13), i % 13));
const DEPTHS = [100, 200] as const;
const ARTIFACTS = { 100: depth100, 200: depth200 };
const ORDERED_DEALS = 1326 * 1225;

function disjointDealCounts(): Uint8Array[] {
  const hands = LABELS.flatMap((label, index) => comboLabelToCombos(label).map(cards => ({ cards, index })));
  const counts = LABELS.map(() => new Uint8Array(LABELS.length));
  for (const { cards: [a, b], index } of hands) {
    for (const { cards: [c, d], index: other } of hands) {
      if (a !== c && a !== d && b !== c && b !== d) counts[index][other]++;
    }
  }
  return counts;
}

function frequency(depth: DeepDepth, decision: DeepDecision, action: DeepAction, label: string): number {
  const chart = deepPreflop(depth, decision);
  return chart.frequencies[label][chart.actions.indexOf(action)];
}

describe('deep heads-up preflop strategy', () => {
  it.each(DEPTHS)('covers all decisions and all 169 hand classes at %i BB', depth => {
    const { exportMinimumPositiveProbability } = deepPreflopModel(depth);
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
        expect(row.every(value => value === 0 || value >= exportMinimumPositiveProbability)).toBe(true);
        expect(row).toHaveLength(chart.actions.length);
        expect(row.reduce((total, value) => total + value, 0)).toBeCloseTo(1, 8);
        expect(chart.reach[label]).toBeGreaterThanOrEqual(0);
        expect(chart.reach[label]).toBeLessThanOrEqual(1);
      }
    }
  });

  it.each(DEPTHS)('uses the learned continuation and improves on the archived chart on the same %i BB holdout', depth => {
    const { model } = ARTIFACTS[depth];
    expect(deepPreflopModel(depth)).toMatchObject({
      continuationId: 'street-bucket-mccfr-v2',
      holdoutNashConvBbPerHand: model.holdoutNashConvBbPerHand,
      exportMinimumPositiveProbability: 0.00001,
    });
    expect(model).toMatchObject({
      rakeBb: 0,
      boardsPerSample: 32768,
      iterations: 2400,
      pilotContinuationDealsPerLine: 750000,
      continuationDealsPerLine: 3000000,
      compatibleDealsPerClassPairPerSample: 2048,
      publicBoardSamplesDisjointUpToSuitAndFlopPermutation: true,
      baseline: { artifact: `data/preflop/archive/deep-${depth}-v1.json` },
    });
    expect(new Set([model.continuationTrainingSeed, model.trainingSeed, model.holdoutSeed]).size).toBe(3);
    expect(model.inSampleNashConvBbPerHand).toBeGreaterThanOrEqual(0);
    expect(model.inSampleNashConvBbPerHand).toBeLessThan(0.0001);
    expect(model.holdoutNashConvBbPerHand).toBeGreaterThanOrEqual(0);
    expect(model.holdoutNashConvBbPerHand).toBeLessThan(0.01);
    expect(model.holdoutNashConvBbPerHand).toBeLessThan(model.baseline.holdoutNashConvBbPerHandUnderNewModel);
    expect(model.exportMaximumRemovedProbabilityPerHandClass).toBeLessThan(
      2 * model.exportMinimumPositiveProbability,
    );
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

  it('recomputes every exported reach, class mass and action aggregate from exact disjoint deals', () => {
    const counts = disjointDealCounts();
    expect(counts.reduce((total, row) => total + row.reduce((sum, count) => sum + count, 0), 0)).toBe(ORDERED_DEALS);

    for (const depth of DEPTHS) {
      const { model, nodes } = ARTIFACTS[depth];
      const reach = [LABELS.map(() => 1), LABELS.map(() => 1)];
      for (const [n, decision] of DEEP_DECISIONS.entries()) {
        const context = `${depth} BB ${decision}`;
        const { chart, dealMass, actionLossBb } = deepPolicy(depth, decision);
        const receipt = model.coverage[decision];
        const exported = nodes[decision].frequencies;
        const actor = n % 2;
        const actingReach = reach[actor];
        const otherReach = reach[1 - actor];
        const rows = LABELS.map(label => exported[label as keyof typeof exported]);
        const classMass = counts.map((row, i) =>
          actingReach[i] * row.reduce((mass, count, j) => mass + count * otherReach[j], 0),
        );
        const mass = classMass.reduce((total, weight) => total + weight, 0);
        expect(mass, context).toBeGreaterThan(0);
        expect(receipt.reach, context).toBeCloseTo(mass / ORDERED_DEALS, 12);
        expect(receipt.mixedClasses, context).toBe(rows.filter((row, i) =>
          actingReach[i] >= 0.01 && row.filter(value => value >= 0.01).length >= 2,
        ).length);

        for (const [i, label] of LABELS.entries()) {
          expect(chart.frequencies[label], context).toEqual(rows[i]);
          expect(chart.reach[label], context).toBeCloseTo(actingReach[i], 12);
          expect(dealMass[label], context).toBeCloseTo(classMass[i] / mass, 12);
          const losses = actionLossBb?.[label];
          expect(losses, context).toHaveLength(rows[i].length);
          expect(losses!.every(loss => Number.isFinite(loss) && loss >= 0), context).toBe(true);
          expect(Math.min(...losses!), context).toBe(0);
        }
        for (const [i, value] of chart.summary.entries()) {
          const rate = rows.reduce((total, row, j) => total + row[i] * classMass[j], 0) / mass;
          expect(value, context).toBeCloseTo(rate, 12);
          expect(receipt.conditionalActionFrequencies[i], context).toBeCloseTo(rate, 12);
        }

        const raise = chart.actions.indexOf('raise');
        if (raise >= 0) reach[actor] = actingReach.map((value, i) => value * rows[i][raise]);
      }
    }
  });

  it('rejects unsupported depths, decisions and flop lines', () => {
    expect(() => deepPreflop(20 as DeepDepth, 'open')).toThrow('Unsupported deep preflop depth');
    expect(() => deepFlop('100' as unknown as DeepDepth, 'single')).toThrow('Unsupported deep preflop depth');
    expect(() => deepPreflop(100, 'vsLimp' as DeepDecision)).toThrow('Unsupported deep preflop decision');
    expect(() => deepFlop(200, 'jam' as DeepLine)).toThrow('Unsupported deep preflop line');
    expect(() => deepFlop(100, '__proto__' as DeepLine)).toThrow('Unsupported deep preflop line');
  });
});
