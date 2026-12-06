import { describe, expect, it } from 'vitest';
import { solverAmount } from './format';

describe('solver amount display', () => {
  it.each([[0, '0'], [20, '20'], [0.5, '0.5'], [1.98000000001, '1.98'], [2.346, '2.35']] as const)(
    'formats %s bb without trailing zeroes', (amount, expected) => {
      expect(solverAmount(amount)).toBe(expected);
    }
  );
});
