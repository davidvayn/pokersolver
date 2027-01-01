import { decodeSolverPlan } from './backend';
import type { ComputeLanes } from './backend';
import { DECISION_MIN_CHECKPOINTS, validateDecisionCheckRequest } from './decision-check';
import type { DecisionCheckRequest } from './decision-check';
import { cardsForCombo } from './live-ranges';
import { requireData, validateCheckpoint, validatePinnedSnapshot, validateSnapshot, validateView } from './protocol';
import type { PostflopGameSpec, RiverOptions, RiverRuntime, RiverSnapshot, RiverView, TrainingSchedule } from './types';

export interface DecisionReplayInput extends DecisionCheckRequest {
  game: PostflopGameSpec;
  snapshot: RiverSnapshot;
  options: RiverOptions;
  retainedMemoryBytes: number;
  computeThreads?: RiverRuntime['computeThreads'];
  allowExtendedMemory?: true;
}

export interface DecisionReplayObservation {
  snapshot: RiverSnapshot;
  view: RiverView;
}

export interface DecisionReplayRequest {
  schemaVersion: 1;
  jobId: number;
  input: DecisionReplayInput;
}

type ReplayIdentity = { schemaVersion: 1; jobId: number; gameKey: string; strategyKey: string };
export type DecisionReplayResponse = ReplayIdentity & (
  | { kind: 'progress'; iterations: number; maximumIterations: number }
  | { kind: 'complete'; observations: DecisionReplayObservation[] }
  | { kind: 'unavailable'; reason: string }
);

const MAX_ITERATIONS = 4096;
const LATER_CHECKS = 4;
const MIN_MEMORY_BYTES = 16 * 1024 * 1024;
export const MAX_COMBINED_MEMORY_BYTES = 4_000_000_000;
const FLOP_ALGORITHM = 'exact-flop-turn-river';
const SCHEDULES: ReadonlyMap<string, TrainingSchedule> = new Map([
  ['exact-river-dcfr-1.5-0-2-f64-v1', 'classic'],
  ['exact-turn-river-dcfr-1.5-0-2-f64-v1', 'classic'],
  [`${FLOP_ALGORITHM}-dcfr-1.5-0-2-f64-v1`, 'classic'],
  [`${FLOP_ALGORITHM}-weighted-dcfr-f64-v1`, 'wide-flop'],
  [`${FLOP_ALGORITHM}-weighted-dcfr-runout-f64-v1`, 'wide-flop-runout'],
  [`${FLOP_ALGORITHM}-weighted-dcfr-dense-f64-v1`, 'wide-flop-dense'],
  [`${FLOP_ALGORITHM}-weighted-dcfr-extended-f64-v1`, 'wide-flop-extended'],
  [`${FLOP_ALGORITHM}-weighted-dcfr-batched-f32x4-f64-v1`, 'wide-flop-batched'],
  [`${FLOP_ALGORITHM}-weighted-dcfr-batched-extended-f32x4-f64-v1`, 'wide-flop-batched-extended'],
  [`${FLOP_ALGORITHM}-weighted-dcfr-seeded-f32x4-f64-v1`, 'wide-flop-seeded'],
  [`${FLOP_ALGORITHM}-weighted-dcfr-compact-v1`, 'wide-flop-compact'],
  [`${FLOP_ALGORITHM}-weighted-dcfr-accelerated-v1`, 'wide-flop-accelerated'],
  [`${FLOP_ALGORITHM}-weighted-dcfr-priority-v1`, 'wide-flop-priority'],
  [`${FLOP_ALGORITHM}-weighted-dcfr-adaptive-v1`, 'wide-flop-adaptive'],
  [`${FLOP_ALGORITHM}-weighted-dcfr-selective-v1`, 'wide-flop-selective'],
  [`${FLOP_ALGORITHM}-weighted-dcfr-cycle-v1`, 'wide-flop-cycle'],
  [`${FLOP_ALGORITHM}-weighted-dcfr-active-v1`, 'wide-flop-active'],
  [`${FLOP_ALGORITHM}-weighted-dcfr-learned-v1`, 'wide-flop-learned'],
  [`${FLOP_ALGORITHM}-weighted-dcfr-conditioned-v1`, 'wide-flop-conditioned'],
]);

type SolveEngine = Pick<typeof import('./pkg/postflop_core.js'), 'RiverSession' | 'postflop_allocation_stats' | 'postflop_reset_allocation_peak'>;
type PlanEngine = Pick<typeof import('./pkg/postflop_core.js'), 'postflop_solver_plan'>;

export function usesExtendedDecisionReplay({ board, ranges }: PostflopGameSpec): boolean {
  return board.length === 3 && ranges.some(range => range.filter(({ comboKey, weight }) =>
    weight > 0 && cardsForCombo(comboKey).every(card => !board.includes(card))).length > 256);
}

export function decisionReplayLimits(input: DecisionReplayInput) {
  const { game, snapshot, options, retainedMemoryBytes, computeThreads, allowExtendedMemory } = input;
  validateDecisionCheckRequest(input);
  requireData(Number.isSafeInteger(options.memoryBudgetBytes) && options.memoryBudgetBytes >= MIN_MEMORY_BYTES &&
    options.memoryBudgetBytes <= MAX_COMBINED_MEMORY_BYTES && Number.isSafeInteger(retainedMemoryBytes) && retainedMemoryBytes >= 0,
    'decision check memory budget');
  validateSnapshot(snapshot, game, options, true);
  requireData(computeThreads === undefined || [1, 4, 8, 10].includes(computeThreads), 'decision check compute lanes');
  const schedule = SCHEDULES.get(snapshot.algorithm);
  if (!schedule || snapshot.warmStart) throw new Error('This frozen training schedule cannot be replayed here.');
  const extended = usesExtendedDecisionReplay(game);
  requireData(allowExtendedMemory === undefined || allowExtendedMemory === true && extended, 'decision check extended memory approval');
  const combinedBudgetBytes = allowExtendedMemory ? MAX_COMBINED_MEMORY_BYTES : options.memoryBudgetBytes;
  const memoryBudgetBytes = combinedBudgetBytes - retainedMemoryBytes;
  if (memoryBudgetBytes < MIN_MEMORY_BYTES) throw new Error('The frozen study leaves insufficient memory for a replay.');

  const interval = Math.max(4, Math.min(32, Math.ceil(snapshot.iterations / 4)));
  const maximumIterations = Math.min(MAX_ITERATIONS, snapshot.iterations + LATER_CHECKS * interval);
  if (snapshot.iterations + (DECISION_MIN_CHECKPOINTS - 1) * interval > maximumIterations) {
    throw new Error('The frozen study exceeds the decision check’s replay update limit.');
  }
  const lanes: ComputeLanes = computeThreads === undefined || computeThreads === 1 ? 0 : computeThreads;
  return { schedule, options: { ...options, memoryBudgetBytes }, lanes, interval, maximumIterations, extended };
}

export function prepareDecisionReplay(input: DecisionReplayInput, planner: PlanEngine) {
  const limits = decisionReplayLimits(input);
  const encoded = JSON.stringify({ game: input.game, options: limits.options, trainingSchedule: limits.schedule });
  const plan = decodeSolverPlan(planner.postflop_solver_plan(encoded, limits.lanes), limits.lanes);
  requireData(plan.gameKey === input.snapshot.gameKey && plan.memoryBudgetBytes === limits.options.memoryBudgetBytes,
    'decision replay preflight changed the game or budget');
  if (!plan.fits) throw new Error('The frozen study leaves insufficient memory for a replay of this game.');
  return { ...limits, plan, encoded };
}

export function replayDecision(
  input: DecisionReplayInput, prepared: ReturnType<typeof prepareDecisionReplay>, engine: SolveEngine,
  memory: WebAssembly.Memory, progress: (iterations: number, maximumIterations: number) => void,
): DecisionReplayObservation[] {
  const { game, snapshot, path } = input;
  const { options, plan, encoded, interval, maximumIterations } = prepared;
  const observations: DecisionReplayObservation[] = [];
  const pathJson = JSON.stringify(path);
  const batch = plan.comboActionCellsUpperBound >= 1_000_000 ? 1 : 8;
  const checkMemory = () => {
    const stats = JSON.parse(engine.postflop_allocation_stats());
    if (memory.buffer.byteLength > options.memoryBudgetBytes || stats.enabled && stats.peakBytes > options.memoryBudgetBytes) {
      throw new Error('The decision replay reached its working memory limit.');
    }
  };
  progress(0, maximumIterations);
  engine.postflop_reset_allocation_peak();
  checkMemory();
  const session = new engine.RiverSession(encoded);
  try {
    requireData(session.game_key() === snapshot.gameKey, 'decision replay changed the game');
    checkMemory();
    let iterations = 0;
    let lastProgress = performance.now();
    for (let checkpoint = snapshot.iterations; checkpoint <= maximumIterations; checkpoint += interval) {
      while (iterations < checkpoint) {
        const updates = Math.min(batch, checkpoint - iterations);
        session.step(updates);
        iterations += updates;
        if (performance.now() - lastProgress >= 500) {
          checkMemory();
          progress(iterations, maximumIterations);
          lastProgress = performance.now();
        }
      }
      const current: unknown = JSON.parse(session.checkpoint());
      checkMemory();
      if (current && typeof current === 'object' && 'strategyKey' in current) {
        validateSnapshot(current, game, options, true);
        requireData(current.gameKey === snapshot.gameKey && current.algorithm === snapshot.algorithm &&
          current.iterations === iterations && current.estimatedPeakBytes === plan.estimatedPeakBytes,
          'decision replay checkpoint identity changed');
        if (iterations === snapshot.iterations) validatePinnedSnapshot(current, snapshot);
        const view: unknown = JSON.parse(session.view(current.strategyKey, pathJson));
        validateView(view, game, current, path);
        requireData(view.state.phase === 'decision' && view.state.toAct === input.actor &&
          view.rows.some(row => row.comboKey === input.comboKey), 'decision replay selection changed');
        observations.push({ snapshot: current, view });
        checkMemory();
        if (observations.length === DECISION_MIN_CHECKPOINTS) break;
      } else {
        validateCheckpoint(current, game, options);
        requireData(current.gameKey === snapshot.gameKey && current.iterations === iterations, 'decision replay checkpoint changed');
        if (iterations === snapshot.iterations) throw new Error('The replay did not reproduce the frozen qualified policy.');
      }
      progress(iterations, maximumIterations);
      lastProgress = performance.now();
    }
    return observations;
  } finally {
    session.free();
  }
}
