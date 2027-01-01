import { describe, expect, it } from 'vitest';
import { comboKey, parseBoard, parseRange, rangeComboCount, type Range } from '@/lib/cards';
import { evaluate, handCategory } from '@/lib/evaluator';
import { cardsForCombo } from './live-ranges';
import { stratifyRange } from './stratified';

function key(holding: string): number {
  const [a, b] = parseBoard(holding);
  return comboKey(a, b);
}

describe('stratified postflop ranges', () => {
  it('preserves exact weights when all positive unblocked combos fit', () => {
    const range = parseRange('KhKd:0.25, AsAh:0.8, JsJd:0, QcJh:0.125');
    const original = new Map(range);
    expect(stratifyRange(range, parseBoard('As9d2c'), 2, 7, key('KhKd'))).toEqual(
      parseRange('KhKd:0.25, QcJh:0.125'),
    );
    expect(range).toEqual(original);
  });

  it('produces reproducible, seed-dependent samples from canonical support', () => {
    const board = parseBoard('As9d2c');
    const range: Range = new Map(Array.from({ length: 1326 }, (_, i) => [i, (i % 13 + 1) / 13]));
    const sample = stratifyRange(range, board, 32, 7);

    expect(sample.size).toBe(32);
    const reordered = stratifyRange(new Map([...range].reverse()), [...board].reverse(), 32, 7);
    expect([...sample]).toEqual([...reordered]);
    expect([...sample.keys()]).not.toEqual([...stratifyRange(range, board, 32, 8).keys()]);
    for (const [combo, weight] of sample) {
      expect(cardsForCombo(combo).every(card => !board.includes(card))).toBe(true);
      expect(weight).toBeGreaterThan(0);
      expect(weight).toBeLessThanOrEqual(1);
    }

    const byCategory = (support: Range) => {
      const masses = new Map<number, number>();
      const total = rangeComboCount(support);
      for (const [combo, weight] of support) {
        const category = handCategory(evaluate([...board, ...cardsForCombo(combo)]));
        masses.set(category, (masses.get(category) ?? 0) + weight / total);
      }
      return masses;
    };
    const expected = byCategory(stratifyRange(range, board, 1326, 7));
    const sampled = byCategory(sample);
    expect(sampled.size).toBe(expected.size);
    for (const [category, mass] of expected) expect(sampled.get(category)).toBeCloseTo(mass, 12);
  });

  it('keeps rare made hands and rescales all weights together under a tight cap', () => {
    const range = parseRange('KsKc, KsKd, KhKc, As3d:0.6, 2c2s:0.01');
    const board = parseBoard('Ac9d2h');
    for (const seed of [1, 2, 3, 4]) {
      const sample = stratifyRange(range, board, 2, seed);
      expect(sample.size).toBe(2);
      expect(sample.get(key('2c2s'))).toBeCloseTo(0.01 / 3.6, 14);
      expect(Math.max(...sample.values())).toBe(1);
    }
  });

  it('keeps flush, backdoor flush, gutshot and double-ended straight draw holdings', () => {
    const range = parseRange('8s4s, 8d4d, 8c7h, 9c8h, 8d4c, 8h4d');
    const sample = stratifyRange(range, parseBoard('JsTs2d'), 5, 8);

    expect(sample.size).toBe(5);
    for (const holding of ['8s4s', '8d4d', '8c7h', '9c8h']) expect(sample.get(key(holding))).toBe(0.5);
    expect(sample.get(key('8d4c')) ?? sample.get(key('8h4d'))).toBe(1);
  });

  it('recognizes wheel draws that use private cards', () => {
    const range = parseRange('Ac4h, Ac6d, Ah6c');
    const sample = stratifyRange(range, parseBoard('2s3d7c'), 2, 9);
    expect(sample.get(key('Ac4h'))).toBe(0.5);
    expect(sample.get(key('Ac6d')) ?? sample.get(key('Ah6c'))).toBe(1);
  });

  it('treats the highest remaining suited blockers separately on the river', () => {
    const range = parseRange('Kh7s, Qh7s, Ks7d, Qs7d');
    const sample = stratifyRange(range, parseBoard('Ah8h2h9d3c'), 3, 6);

    expect(sample.size).toBe(3);
    expect(sample.get(key('Kh7s'))).toBe(0.5);
    expect(sample.get(key('Qh7s'))).toBe(0.5);
    expect(sample.get(key('Ks7d')) ?? sample.get(key('Qs7d'))).toBe(1);
  });

  it('caps inclusion at one and corrects the other weights to the remaining mass', () => {
    const range = parseRange('QcJh:0.85, QdJc:0.1, QhJd:0.06');
    const board = parseBoard('As9d2c');
    for (const seed of [1, 2, 3, 4]) {
      const sample = stratifyRange(range, board, 2, seed);
      expect(sample.size).toBe(2);
      expect(sample.get(key('QcJh'))).toBe(0.85);
      expect(sample.get(key('QdJc')) ?? sample.get(key('QhJd'))).toBeCloseTo(0.16, 15);
    }
  });

  it('samples according to the original mass and does not weight the selection twice', () => {
    const range = parseRange('QcJh:0.65, QdJc:0.25, QhJd:0.1');
    const board = parseBoard('As9d2c');
    const draws = 1024;
    const counts = new Map<number, number>();
    for (let seed = 0; seed < draws; seed++) {
      const sample = stratifyRange(range, board, 1, seed);
      expect(sample.size).toBe(1);
      for (const [combo, weight] of sample) counts.set(combo, (counts.get(combo) ?? 0) + weight);
    }
    for (const [combo, weight] of range) expect((counts.get(combo) ?? 0) / draws).toBeCloseTo(weight, 1);
  });

  it('reserves a required holding without changing its own relative reach', () => {
    const range = parseRange('QcJh:0.0001, QdJc:0.4, QhJd:0.2');
    const board = parseBoard('As9d2c');
    const hero = key('QcJh');
    const sample = stratifyRange(range, board, 2, 11, hero);

    expect(sample.size).toBe(2);
    expect(sample.get(hero)).toBe(0.0001);
    expect(rangeComboCount(sample)).toBeCloseTo(rangeComboCount(range), 15);
    expect(stratifyRange(range, board, 1, 11, hero)).toEqual(new Map([[hero, 0.0001]]));
  });

  it('rejects unavailable required holdings and malformed sampling inputs', () => {
    const range = parseRange('As2h, 8s4s, 7s6s:0');
    const board = parseBoard('As9d2c');
    for (const hero of [key('As2h'), key('7s6s'), key('KhKd'), -1, 1326]) {
      expect(() => stratifyRange(range, board, 2, 6, hero)).toThrow('required holding');
    }
    expect(() => stratifyRange(range, board, 0, 6)).toThrow('positive integer');
    expect(() => stratifyRange(range, board, 2, Infinity)).toThrow('seed');
    expect(() => stratifyRange(range, parseBoard('AsAs2c'), 2, 6)).toThrow('unique board cards');
    expect(() => stratifyRange(new Map([[key('8s4s'), NaN]]), board, 2, 6)).toThrow('weights');
  });
});
