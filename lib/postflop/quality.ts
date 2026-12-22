import type { SolverPlan } from './backend';
import type { PostflopGameSpec, RiverSnapshot } from './types';

/** A stopping tolerance, never a different betting tree or continuation model.
 * The core/audit default stays at 0.5%; only a new interactive study starts fast. */
export const DEFAULT_STUDY_TARGET = 0.02;
export const STUDY_QUALITY_PRESETS = [
  { value: '0.02', label: 'Quick study · 2% of starting pot' },
  { value: '0.01', label: 'Balanced · 1% of starting pot' },
  { value: '0.005', label: 'Standard · 0.5% of starting pot' },
  { value: '0.001', label: 'Detailed · 0.1% of starting pot' },
  { value: '0.0001', label: 'Fine · 0.01% of starting pot' },
];

// Large all-ins are the volatile actions addressed by the weighted schedule.
// This selection affects training only. Every solve still certifies the full game.
export function useWideFlopSchedule(game: PostflopGameSpec): boolean {
  return game.board.length === 3 && game.betting.includeAllIn
    && Math.min(...game.stacks) >= 10 * (game.potBeforeStreet + game.streetBets[0] + game.streetBets[1])
    && game.ranges.every(range => {
      // The planner has validated keys and uniqueness. Match its removal of
      // zero-weight and board-blocked hands before choosing a schedule.
      let live = 0;
      for (const { comboKey, weight } of range) {
        if (weight === 0) continue;
        const high = Math.floor((1 + Math.sqrt(1 + 8 * comboKey)) / 2);
        const low = comboKey - high * (high - 1) / 2;
        if (!game.board.includes(high) && !game.board.includes(low) && ++live >= 16) return true;
      }
      return false;
    });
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

// Call only after the all-in tables fit at the chosen lane count. Keep
// early checks for smaller plans and the more permissive study targets.
export function runoutChecks(
  plan: Pick<SolverPlan, 'maximumPrivateRows' | 'comboActionCellsUpperBound'>,
  targetPotFraction: number,
) {
  return plan.maximumPrivateRows > 32 && runoutSchedule(plan.maximumPrivateRows) !== null
    && plan.comboActionCellsUpperBound >= 10_000_000 && targetPotFraction <= 0.005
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
