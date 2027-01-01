import type { SolverPlan } from './backend';
import type { CoreSize, CoreStreetGrid, PostflopGameSpec, RiverSnapshot, TrainingSchedule } from './types';

/** A stopping tolerance, never a different betting tree or continuation model.
 * Chart imports keep the Standard ceiling even when changing study settings. */
export const DEFAULT_STUDY_TARGET = 0.005;
export const STUDY_QUALITY_PRESETS = [
  { value: '0.02', label: 'Quick study · 2% of starting pot' },
  { value: '0.01', label: 'Balanced · 1% of starting pot' },
  { value: '0.005', label: 'Standard · 0.5% of starting pot' },
  { value: '0.001', label: 'Detailed · 0.1% of starting pot' },
  { value: '0.0001', label: 'Fine · 0.01% of starting pot' },
];
export const DEEP_QUALITY_PRESETS = STUDY_QUALITY_PRESETS.filter(preset => Number(preset.value) <= DEFAULT_STUDY_TARGET);
const LARGE_FLOP_CELLS = 10_000_000;
const MEDIUM_FLOP_CELLS = 8_000_000;

function liveCombos(game: PostflopGameSpec, range: PostflopGameSpec['ranges'][number], limit: number): number {
  // The base planner has already validated the keys and removed blockers and
  // zero-weight hands from its counts. Keep schedule selection on that support.
  let live = 0;
  for (const { comboKey, weight } of range) {
    if (weight === 0) continue;
    const high = Math.floor((1 + Math.sqrt(1 + 8 * comboKey)) / 2);
    const low = comboKey - high * (high - 1) / 2;
    if (!game.board.includes(high) && !game.board.includes(low) && ++live >= limit) break;
  }
  return live;
}

// Large all-ins are the volatile actions addressed by the weighted schedule.
// This selection affects training only. Every solve still certifies the full game.
export function useWideFlopSchedule(game: PostflopGameSpec): boolean {
  return game.board.length === 3 && game.betting.includeAllIn
    && Math.min(...game.stacks) >= 10 * (game.potBeforeStreet + game.streetBets[0] + game.streetBets[1])
    && game.ranges.every(range => liveCombos(game, range, 16) >= 16);
}

/** Avoid stepping straight from 8 to 32 on rapidly converging large trees.
 * A check freezes/evaluates the actual policy; it cannot change training or
 * relax the requested target. Keep later checks bounded to amortize BR work. */
export function shouldCheckPolicy(iteration: number, largeTree = false, wideFlop = false): boolean {
  // Wide trees have expensive full best-response walks. Certify every
  // 64 updates from the start, without changing the requested tolerance.
  if (largeTree && wideFlop) return iteration > 0 && iteration % 64 === 0;
  // On multi-million-cell layouts these full response/hash traversals cost
  // seconds. Spend the first 12 updates training, rather than certifying two
  // transient opening averages. No policy is served during that warm-up.
  if (largeTree && iteration < 12) return false;
  if (largeTree && iteration === 12) return true;
  return iteration === 1 || iteration === 8 || iteration === 16 || iteration === 24
    || iteration === 32 || iteration === 48 || (iteration >= 64 && iteration % 32 === 0);
}

// Near the requested limit another full block of 64 updates can overshoot.
// This only schedules the next exact evaluation. No result is extrapolated.
export function nextRunoutCheck(iteration: number, quality: Pick<RiverSnapshot['quality'], 'nashConvBb' | 'requestedTargetBb'>): number {
  const ratio = quality.nashConvBb / quality.requestedTargetBb;
  return iteration + (ratio <= 1.1 ? 16 : ratio <= 1.4 ? 32 : 64);
}

// The recorded schedule is part of a frozen strategy's identity. Wider
// coverage must not change which table widths older replays use.
export function runoutSchedule(width: number) {
  if (width <= 32) return 'wide-flop-runout';
  if (width <= 128) return 'wide-flop-dense';
  if (width <= 256) return 'wide-flop-extended';
  return null;
}

function eligibleSeededGame(game: PostflopGameSpec, targetPotFraction: number): boolean {
  return targetPotFraction === 0.005
    && game.betting.maxRaises === 0 && game.betting.streets[2].bets.every(sizes => {
      if (sizes.length !== 1) return false;
      // Exclude fixed sizes that can never be distinct from the shove.
      // Each arrival still checks the actual legal shape in the core.
      const [size] = sizes;
      return size.kind === 'pot' || (size.chips >= game.betting.minBet && size.chips < Math.min(...game.stacks));
    })
    && useWideFlopSchedule(game);
}

export function useSeededFlopSchedule(
  game: PostflopGameSpec,
  plan: Pick<SolverPlan, 'comboActionCellsUpperBound' | 'workerThreads'>,
  targetPotFraction: number,
): boolean {
  if (!plan.workerThreads || plan.comboActionCellsUpperBound < MEDIUM_FLOP_CELLS ||
    !eligibleSeededGame(game, targetPotFraction)) return false;
  const widths = game.ranges.map(range => liveCombos(game, range, 257));
  // Equity seeding also helps medium flops. The existing kernel uses its
  // ordinary f64 river path here. Keep the separate SIMD eligibility intact.
  if (widths.every(n => n >= 32 && n < 64)) return true;
  return plan.comboActionCellsUpperBound >= LARGE_FLOP_CELLS && widths.every(n => n >= 64 && n <= 256);
}

function isRaiseEnabledChartFlop(game: PostflopGameSpec): boolean {
  const { betting, stacks, unitsPerBb } = game;
  if (game.board.length !== 3 || game.toAct !== 0 || game.acted.some(Boolean)
    || game.streetBets.some(Boolean) || game.raises !== 0 || betting.maxRaises !== 1
    || betting.minBet !== unitsPerBb || stacks[0] !== stacks[1]) return false;

  const [flop, turn, river] = betting.streets;
  const hasPotBet = (sizes: CoreSize[], basisPoints: number) => sizes.some(size =>
    size.kind === 'pot' && size.basisPoints === basisPoints);
  const hasShove = (sizes: CoreSize[]) => sizes.some(size => size.kind === 'to' && size.chips === stacks[0]);
  const continuation = (grid: CoreStreetGrid, basisPoints: number) =>
    grid.raises.every(sizes => sizes.length === 0) && grid.bets.every(sizes => hasPotBet(sizes, basisPoints)
      && (betting.includeAllIn ? sizes.length === 1 : sizes.length === 2 && hasShove(sizes)));
  return flop.bets.every(sizes => hasPotBet(sizes, 3300))
    && (betting.includeAllIn || (game.potBeforeStreet === 5 * unitsPerBb
      && flop.bets.every(hasShove) && flop.raises.every(hasShove)))
    && continuation(turn, 5000) && continuation(river, 7500);
}

export function useCompactFlopSchedule(
  game: PostflopGameSpec,
  plan: Pick<SolverPlan, 'comboActionCellsUpperBound' | 'maximumPrivateRows'>,
  targetPotFraction: number,
): boolean {
  if (plan.maximumPrivateRows > 1176) return false;
  // Raised chart trees can be large even at low SPR and with narrow or
  // uneven ranges. The general packed walk covers raises when a specialized
  // betting shape does not apply. The same full-tree check qualifies it.
  if (targetPotFraction <= DEFAULT_STUDY_TARGET && isRaiseEnabledChartFlop(game)) return true;
  return plan.maximumPrivateRows > 256
    && plan.comboActionCellsUpperBound >= LARGE_FLOP_CELLS && eligibleSeededGame(game, targetPotFraction)
    && game.ranges.every(range => liveCombos(game, range, 64) >= 64);
}

/** Use the same packed layouts for a fresh game and a retained-policy audit.
 * The caller checks eligibility and the budget for each available layout. */
export function compactTrainingSchedules(game: PostflopGameSpec): TrainingSchedule[] {
  // Without raises on later streets, the very deep chart needed more
  // updates on cycle and could not use the raised river kernel.
  const useCycle = game.betting.maxRaises === 1
    && (game.betting.includeAllIn || game.stacks[0] <= 20 * game.potBeforeStreet);
  const fallback: TrainingSchedule[] = useCycle
    ? ['wide-flop-cycle', 'wide-flop-selective'] : ['wide-flop-selective'];
  if (isRaiseEnabledChartFlop(game) && game.betting.includeAllIn) {
    // On short shove trees the fitted prior can qualify before the active
    // cache starts. Keep the earlier schedules available for tight budgets.
    if (game.stacks[0] <= game.potBeforeStreet / 2 && game.ranges.every(range => range.length <= 256)) {
      return ['wide-flop-learned', ...fallback];
    }
    if (game.stacks[0] <= game.potBeforeStreet / 2) return fallback;
    return ['wide-flop-active', ...fallback];
  }
  return fallback;
}

// Call only after the all-in tables fit at the chosen lane count. Keep
// early checks for smaller plans and the more permissive study targets.
export function runoutChecks(
  plan: Pick<SolverPlan, 'maximumPrivateRows' | 'comboActionCellsUpperBound'>,
  targetPotFraction: number,
  schedule?: TrainingSchedule,
  game?: PostflopGameSpec,
) {
  // These are empirical first audit times for each version. A miss
  // always schedules another full evaluation.
  if (schedule === 'wide-flop-conditioned') {
    // A different prior changes the early trajectory. Limit extrapolation
    // after a missed check so a noisy opening cannot delay the next audit
    // for most of another solve. Only the full evaluator can finish a job.
    const spr = game ? game.stacks[0] / game.potBeforeStreet : 0;
    const short = plan.maximumPrivateRows <= 256 && spr <= 0.5;
    const first = !game ? 88 : short ? 24
      : plan.maximumPrivateRows <= 256 ? (spr >= 1.25 && spr <= 2 ? 92 : 104)
      : game.betting.includeAllIn ? (spr >= 6 ? 140 : 116)
      : spr > 20 ? 168 : 108;
    const next: typeof nextBatchedCheck = (iteration, quality) =>
      Math.min(nextMediumSeededCheck(iteration, quality), iteration + (short ? 8 : 32));
    return { first, next };
  }
  if (schedule === 'wide-flop-learned') {
    // The teacher's quality does not certify the new game. Start checking
    // earlier on short shove trees and always use both full best responses.
    const spr = game ? game.stacks[0] / game.potBeforeStreet : 0;
    const first = !game ? 88
      : plan.maximumPrivateRows <= 256 ? (spr <= 0.5 ? 24 : spr >= 1.25 && spr <= 2 ? 92 : 104)
      : game.betting.includeAllIn ? (spr >= 6 ? 144 : 120)
      : spr > 20 ? 160 : 108;
    return { first, next: nextBatchedCheck };
  }
  if (schedule === 'wide-flop-active') {
    // These are only checkpoints. Every result must still pass the full
    // profile and both best responses, including temporarily deferred lines.
    // The narrow charts either qualified at 92 or needed a second walk
    // near 104. Use the latter check for very short or deeper stacks.
    const first = plan.maximumPrivateRows > 256 ? 124
      : game && game.stacks[0] < 1.25 * game.potBeforeStreet ? 108
      : game && game.stacks[0] > 2 * game.potBeforeStreet ? 104 : 92;
    return { first, next: nextBatchedCheck };
  }
  if (schedule === 'wide-flop-selective' || schedule === 'wide-flop-cycle') {
    const first = plan.maximumPrivateRows <= 512 ? 88 : plan.maximumPrivateRows <= 1024 ? 98 : 106;
    // Skip the failed early audit on wide single-raised games. This changes
    // neither training nor qualification, and shallower games still check early.
    if (game && targetPotFraction === DEFAULT_STUDY_TARGET && plan.maximumPrivateRows > 512
      && !game.betting.includeAllIn && isRaiseEnabledChartFlop(game)
      && game.stacks[0] >= 10 * game.potBeforeStreet) {
      return { first: game.stacks[0] > 20 * game.potBeforeStreet ? 170 : 110, next: nextBatchedCheck };
    }
    // With one to two pots behind, both measured narrow raised games
    // missed at 88. Avoid that walk and the subsequent long estimate.
    if (schedule === 'wide-flop-cycle' && game && targetPotFraction === DEFAULT_STUDY_TARGET
      && plan.maximumPrivateRows <= 256 && plan.comboActionCellsUpperBound > LARGE_FLOP_CELLS
      && game.stacks[0] >= game.potBeforeStreet && game.stacks[0] <= 2 * game.potBeforeStreet
      && isRaiseEnabledChartFlop(game)) {
      return { first: 104, next: nextBatchedCheck };
    }
    // The measured 100 BB five-bet chart game finished at 88 updates with
    // 0.0342% NashConv. Try an earlier full check on similarly short, cheap
    // trees. Keep the ordinary first checkpoint as a backstop after a miss.
    if (game && targetPotFraction === DEFAULT_STUDY_TARGET && plan.maximumPrivateRows <= 256
      && plan.comboActionCellsUpperBound <= LARGE_FLOP_CELLS
      && game.stacks[0] <= game.potBeforeStreet / 2 && isRaiseEnabledChartFlop(game)) {
      const next: typeof nextBatchedCheck = (iteration, quality) => {
        const estimated = nextBatchedCheck(iteration, quality);
        return iteration < first ? Math.min(first, estimated) : estimated;
      };
      return { first: 32, next };
    }
    return { first, next: nextBatchedCheck };
  }
  if (schedule === 'wide-flop-adaptive') {
    const first = plan.maximumPrivateRows <= 512 ? 88 : plan.maximumPrivateRows <= 1024 ? 100 : 108;
    return { first, next: nextBatchedCheck };
  }
  if (schedule === 'wide-flop-priority') {
    // Near full support the first complete two-seat audit is expensive.
    const first = plan.maximumPrivateRows <= 512 ? 100 : plan.maximumPrivateRows <= 1024 ? 108 : 116;
    return { first, next: nextBatchedCheck };
  }
  if (schedule === 'wide-flop-seeded' && plan.maximumPrivateRows < 64) {
    // Narrow seeded flops were still above Standard at 160. Start there
    // and use the observed gap to schedule the next full evaluation.
    return { first: 160, next: nextMediumSeededCheck };
  }
  if (schedule === 'wide-flop-seeded' || schedule === 'wide-flop-compact' || schedule === 'wide-flop-accelerated') {
    return { first: 112, next: nextBatchedCheck };
  }
  return plan.maximumPrivateRows > 32 && runoutSchedule(plan.maximumPrivateRows) !== null
    && plan.comboActionCellsUpperBound >= LARGE_FLOP_CELLS && targetPotFraction <= 0.005
    ? { first: 128, next: nextDenseCheck }
    : { first: 64, next: nextRunoutCheck };
}

// On large dense flops a full frozen-policy traversal is expensive. Use the
// observed gap to schedule the next check, with a bounded wait even if the
// convergence curve changes. This estimate never qualifies a strategy.
export function nextDenseCheck(iteration: number, quality: Pick<RiverSnapshot['quality'], 'nashConvBb' | 'requestedTargetBb'>): number {
  const ratio = quality.nashConvBb / quality.requestedTargetBb;
  // The measured wide flop gaps decreased roughly as t^(-1.5).
  const estimated = iteration * (Math.cbrt(ratio * ratio) - 1);
  return iteration + Math.min(96, Math.max(8, 8 * Math.ceil(estimated / 8)));
}

// The batched pilot fell from 0.01975 BB at 128 updates to 0.00958
// at 200 (roughly t^-1.6). Smaller increments limit excess river visits
// near the threshold. This only schedules another complete certification.
export function nextBatchedCheck(iteration: number, quality: Pick<RiverSnapshot['quality'], 'nashConvBb' | 'requestedTargetBb'>): number {
  const ratio = quality.nashConvBb / quality.requestedTargetBb;
  const estimated = iteration * (ratio ** (1 / 1.6) - 1);
  return iteration + Math.min(96, Math.max(4, 4 * Math.ceil(estimated / 4)));
}

// On the 32-hand base and expanded flops the measured gap near Standard
// decayed closer to t^-2. Check earlier, retaining the same 4–96 update bounds.
function nextMediumSeededCheck(iteration: number, quality: Pick<RiverSnapshot['quality'], 'nashConvBb' | 'requestedTargetBb'>): number {
  const estimated = iteration * (Math.sqrt(quality.nashConvBb / quality.requestedTargetBb) - 1);
  return iteration + Math.min(96, Math.max(4, 4 * Math.ceil(estimated / 4)));
}
