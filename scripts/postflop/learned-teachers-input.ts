import { cardRank, cardSuit, parseBoard, RANKS } from '@/lib/cards';
import { buildDeepSetup } from '@/lib/postflop/deep-setup';
import { DEFAULT_STUDY_TARGET } from '@/lib/postflop/quality';
import { deepStudyBudget } from '@/lib/postflop/session';
import type { PostflopGameSpec, RiverOptions, TrainingSchedule } from '@/lib/postflop/types';
import type { DeepDepth, DeepLine } from '@/lib/preflop/deep';

// Ordered training corpus for the bundled v1 policy. Evaluation uses other flops.
const DEFAULT_TEACHERS = [
  '100-fiveBet:Ts9s8s:48',
  '100-fourBet:Kd8s3s:104',
  '200-fiveBet:QhQd4c:112',
  '200-fourBet:6h5c2h:120',
  '100-threeBet:Tc9d4d:128',
  '100-single:Kc9h5c:128',
];

// Preserve the original six-game artifact recipe and extend the corpus
// with both deep, wide pot types for the history and range prior.
export function buildConditionedTeachers() {
  return buildLearnedTeachers([
    ...DEFAULT_TEACHERS,
    '200-threeBet:Qc8d4c:164',
    '200-single:Ks6s3h:188',
  ]);
}

// Use the unchanged cold solver to produce all teacher labels.
const TEACHER_SCHEDULES: Record<DeepDepth, Record<DeepLine, TrainingSchedule>> = {
  100: { single: 'wide-flop-cycle', threeBet: 'wide-flop-active', fourBet: 'wide-flop-active', fiveBet: 'wide-flop-cycle' },
  200: { single: 'wide-flop-selective', threeBet: 'wide-flop-active', fourBet: 'wide-flop-active', fiveBet: 'wide-flop-active' },
};

interface Teacher {
  game: PostflopGameSpec;
  options: RiverOptions;
  trainingSchedule: TrainingSchedule;
  iterations: number;
  maxIterations: number;
}

export function buildLearnedTeachers(specifications: readonly string[] = []): Teacher[] {
  const seen = new Set<string>();
  return (specifications.length ? specifications : DEFAULT_TEACHERS).map(specification => {
    const match = /^(100|200)-(single|threeBet|fourBet|fiveBet):([^:]+):([1-9]\d*)(?::([1-9]\d*))?$/.exec(specification);
    if (!match) throw new Error(`Expected DEPTH-LINE:FLOP:ITERATIONS[:MAX_ITERATIONS], got ${specification}`);
    const [, depthText, lineText, board, iterationsText, maxIterationsText] = match;
    const depth = Number(depthText) as DeepDepth;
    const line = lineText as DeepLine;
    const iterations = Number(iterationsText);
    if (iterations > 1_000_000) throw new Error(`Expected 1 to 1,000,000 iterations, got ${iterationsText}`);
    const maxIterations = maxIterationsText ? Number(maxIterationsText) : Math.min(iterations * 2, 1_000_000);
    if (maxIterations < iterations || maxIterations > 1_000_000) {
      throw new Error(`Expected max iterations between ${iterations} and 1,000,000, got ${maxIterationsText}`);
    }

    const cards = parseBoard(board);
    if (cards.length !== 3 || new Set(cards).size !== 3) throw new Error(`Expected three distinct flop cards, got ${board}`);
    const ranks = new Set(cards.map(card => RANKS[cardRank(card)]));
    const suits = new Set(cards.map(cardSuit));
    // A-J-7 rainbow is the main holdout. The widened single-raised benchmark
    // also uses trip deuces, which remain held out under suit permutations.
    if (['A', 'J', '7'].some(rank => ranks.has(rank)) || (ranks.size === 3 && suits.size === 3)
      || (ranks.size === 1 && ranks.has('2'))) {
      throw new Error(`Training flop ${board} overlaps a holdout rank or texture`);
    }
    const key = `${depth}-${line}:${cards.slice().sort((a, b) => a - b).join(',')}`;
    if (seen.has(key)) throw new Error(`Duplicate teacher ${specification}`);
    seen.add(key);

    const { game, metadata } = buildDeepSetup({ depth, line, board, expanded: true });
    return {
      game,
      options: { targetPotFraction: DEFAULT_STUDY_TARGET, memoryBudgetBytes: deepStudyBudget(metadata) },
      trainingSchedule: TEACHER_SCHEDULES[depth][line],
      iterations,
      maxIterations,
    };
  });
}
