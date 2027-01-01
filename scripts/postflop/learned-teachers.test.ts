import { describe, expect, it } from 'vitest';
import { cardRank, cardSuit, cardToStr, RANKS } from '@/lib/cards';
import { buildDeepSetup } from '@/lib/postflop/deep-setup';
import { verifyFullRangeSetup } from '@/lib/postflop/full-range-verification';
import type { DeepDepth, DeepLine } from '@/lib/preflop/deep';
import { buildConditionedTeachers, buildLearnedTeachers } from './learned-teachers-input';

const cases = [
  [100, 'fiveBet', 'wide-flop-cycle'],
  [100, 'fourBet', 'wide-flop-active'],
  [200, 'fiveBet', 'wide-flop-active'],
  [200, 'fourBet', 'wide-flop-active'],
  [100, 'threeBet', 'wide-flop-active'],
  [100, 'single', 'wide-flop-cycle'],
] as const satisfies readonly (readonly [DeepDepth, DeepLine, string])[];

describe('learned postflop teacher requests', () => {
  it('adds both broad 200 BB games without changing the earlier fit or its holdouts', () => {
    const teachers = buildConditionedTeachers();
    expect(teachers.slice(0, 6)).toEqual(buildLearnedTeachers());
    expect(teachers.slice(6)).toEqual(buildLearnedTeachers(['200-threeBet:Qc8d4c:164', '200-single:Ks6s3h:188']));
    expect(teachers.slice(6).map(t => t.trainingSchedule)).toEqual(['wide-flop-active', 'wide-flop-selective']);
  });

  it('covers the fitting corpus using every exact weight and the expanded menu', () => {
    const teachers = buildLearnedTeachers();
    expect(teachers).toHaveLength(cases.length);
    expect(buildLearnedTeachers()).toEqual(teachers);
    for (const [index, [depth, line, schedule]] of cases.entries()) {
      const { game, options, trainingSchedule, iterations, maxIterations } = teachers[index];
      const board = game.board.map(cardToStr).join(' ');
      const input = { depth, line, board };
      const compact = buildDeepSetup(input);
      const { comboCounts } = verifyFullRangeSetup(input, compact);
      expect(game).toEqual(buildDeepSetup({ ...input, expanded: true }).game);
      expect(game.ranges).toEqual(compact.game.ranges);
      expect(game.ranges.map(range => range.length)).toEqual(comboCounts);
      expect(game.betting.maxRaises).toBe(1);
      expect(trainingSchedule).toBe(schedule);
      expect(options).toEqual({ targetPotFraction: 0.005, memoryBudgetBytes: line === 'single' ? 4_000_000_000 : 2 ** 31 });
      expect(iterations).toBeGreaterThan(0);
      expect(maxIterations).toBe(iterations * 2);

      const ranks = new Set(game.board.map(card => RANKS[cardRank(card)]));
      const suits = new Set(game.board.map(cardSuit));
      expect(Array.from(ranks).every(rank => !'AJ7'.includes(rank))).toBe(true);
      expect(ranks.size < 3 || suits.size < 3).toBe(true);
    }
  });

  it('accepts a curated list and preserves its requested budgets', () => {
    const requests = buildLearnedTeachers(['100-fourBet:Kd8s3s:92', '200-fiveBet:Qh Qd 4c:108:168']);
    expect(requests.map(({ game, iterations, maxIterations, trainingSchedule }) => ({
      board: game.board.map(cardToStr), iterations, maxIterations, trainingSchedule,
    }))).toEqual([
      { board: ['Kd', '8s', '3s'], iterations: 92, maxIterations: 184, trainingSchedule: 'wide-flop-active' },
      { board: ['Qh', 'Qd', '4c'], iterations: 108, maxIterations: 168, trainingSchedule: 'wide-flop-active' },
    ]);
  });

  it.each(['AcJd7h', 'AhKd8d', 'Qh8d3c', '2d2c2s'])('rejects holdout overlap on %s', board => {
    expect(() => buildLearnedTeachers([`100-fourBet:${board}:92`])).toThrow(/holdout rank or texture/);
  });

  it('rejects duplicate games and invalid request parameters', () => {
    expect(() => buildLearnedTeachers(['100-fourBet:Kd8s3s:92', '100-fourBet:3s8sKd:144'])).toThrow(/Duplicate teacher/);
    expect(() => buildLearnedTeachers(['25-single:Kd8s3s:92'])).toThrow(/DEPTH-LINE/);
    expect(() => buildLearnedTeachers(['100-fourBet:KdKd3s:92'])).toThrow(/three distinct flop cards/);
    expect(() => buildLearnedTeachers(['100-fourBet:Kd8s3s:0'])).toThrow(/ITERATIONS/);
    expect(() => buildLearnedTeachers(['100-fourBet:Kd8s3s:1000001'])).toThrow(/1 to 1,000,000 iterations/);
    expect(() => buildLearnedTeachers(['100-fourBet:Kd8s3s:92:91'])).toThrow(/max iterations/);
    expect(() => buildLearnedTeachers(['100-fourBet:Kd8s3s:92:1000001'])).toThrow(/max iterations/);
  });
});
