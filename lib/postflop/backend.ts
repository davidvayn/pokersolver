import { compactTrainingSchedules, runoutSchedule, useSeededFlopSchedule, useCompactFlopSchedule, useWideFlopSchedule } from './quality';
import type { FlopInitialization, PostflopGameSpec, RiverOptions, TrainingSchedule } from './types';

/** Execution changes only: every backend solves the same exact f64 game. */
export type ComputeLanes = 0 | 4 | 8 | 10;
export interface SolverPlan {
  schemaVersion: 1;
  gameKey: string;
  estimatedPeakBytes: number;
  memoryBudgetBytes: number;
  fits: boolean;
  workerThreads: ComputeLanes;
  comboActionCellsUpperBound: number;
  publicNodesUpperBound: number;
  maximumPrivateRows: number;
}

export function decodeSolverPlan(raw: string, lanes: ComputeLanes): SolverPlan {
  const reply = JSON.parse(raw);
  if (reply?.ok === false && typeof reply.error?.code === 'string' && typeof reply.error.message === 'string') {
    throw new Error(`${reply.error.code}: ${reply.error.message}`);
  }
  return validateSolverPlan(reply?.ok === true ? reply.result : undefined, lanes);
}

export function validateSolverPlan(plan: SolverPlan | undefined, lanes: ComputeLanes): SolverPlan {
  if (![0, 4, 8, 10].includes(lanes) || plan?.schemaVersion !== 1 || typeof plan.gameKey !== 'string' || !/^[a-f0-9]{64}$/.test(plan.gameKey)
    || plan.workerThreads !== lanes || typeof plan.fits !== 'boolean'
    || ![plan.estimatedPeakBytes, plan.memoryBudgetBytes, plan.comboActionCellsUpperBound, plan.publicNodesUpperBound, plan.maximumPrivateRows]
      .every(value => Number.isSafeInteger(value) && value >= 0)
    || plan.memoryBudgetBytes < 16_777_216 || plan.memoryBudgetBytes > 4_000_000_000
    || plan.estimatedPeakBytes === 0 || plan.publicNodesUpperBound === 0
    || plan.maximumPrivateRows < 1 || plan.maximumPrivateRows > 1326
    || plan.fits !== (plan.estimatedPeakBytes <= plan.memoryBudgetBytes)) {
    throw new Error('Invalid solving-layout preflight; no backend was started');
  }
  return plan;
}

/** Small/river games avoid pool startup. Larger jobs try only bounded lanes
 * whose complete working-layout projection fits the user's unchanged budget.
 * Hardware concurrency is not used as a free-RAM estimate.
 */
export function chooseSolverPlan(
  planner: (lanes: ComputeLanes) => SolverPlan,
  boardCards: number,
  sharedMemory: boolean,
  hardwareConcurrency: number,
): SolverPlan {
  const serial = planner(0);
  if (!serial.fits) return serial;
  for (const count of threadedLanes(serial, boardCards, sharedMemory, hardwareConcurrency)) {
    const plan = checkedPlan(serial, planner(count));
    if (plan.fits) return plan;
  }
  return serial;
}

function threadedLanes(
  serial: SolverPlan,
  boardCards: number,
  sharedMemory: boolean,
  hardwareConcurrency: number,
): ComputeLanes[] {
  if (boardCards === 5 || !sharedMemory || !Number.isSafeInteger(hardwareConcurrency) || hardwareConcurrency < 4
    || serial.maximumPrivateRows < 8 || serial.comboActionCellsUpperBound < 100_000) return [];
  // A flop traverses both turn and river arrivals on every update.
  // Enough disjoint chance work is available at smaller widths than on turns.
  const eightLaneCells = boardCards === 3 ? 2_000_000 : 5_000_000;
  const lanes: ComputeLanes[] = hardwareConcurrency >= 8 && serial.comboActionCellsUpperBound >= eightLaneCells ? [8, 4] : [4];
  if (boardCards === 3 && hardwareConcurrency >= 10 && serial.comboActionCellsUpperBound >= 4_000_000) {
    lanes.unshift(10);
  }
  return lanes;
}

function checkedPlan(reference: SolverPlan, candidate: SolverPlan): SolverPlan {
  if (candidate.gameKey !== reference.gameKey || candidate.memoryBudgetBytes !== reference.memoryBudgetBytes) {
    throw new Error('Solving-layout preflight changed game or budget');
  }
  return candidate;
}

/** Preview and start use the same layout and never change the game's budget. */
export function chooseWorkerPlan(
  planner: (lanes: ComputeLanes, schedule?: TrainingSchedule) => SolverPlan,
  game: PostflopGameSpec,
  options: RiverOptions,
  sharedMemory: boolean,
  hardwareConcurrency: number,
  initialization?: FlopInitialization,
): { plan: SolverPlan; schedule?: TrainingSchedule } {
  const serial = planner(0);
  if (serial.memoryBudgetBytes !== options.memoryBudgetBytes) {
    throw new Error('Solving-layout preflight changed the requested budget');
  }
  const boardCards = game.board.length;
  const { targetPotFraction } = options;
  // An explicit request must run this model on the original game. Never
  // report a different schedule as a learned-policy measurement.
  if (initialization !== undefined) {
    if ((initialization !== 'learned' && initialization !== 'conditioned') || !useCompactFlopSchedule(game, serial, targetPotFraction)) {
      throw new Error('Learned initialization requires an eligible compact flop');
    }
    const schedule = initialization === 'conditioned' ? 'wide-flop-conditioned' : 'wide-flop-learned';
    const candidates = threadedLanes(serial, boardCards, sharedMemory, hardwareConcurrency);
    for (const lanes of candidates) {
      const plan = checkedPlan(serial, planner(lanes, schedule));
      if (plan.fits) return { plan, schedule };
    }
    return { plan: checkedPlan(serial, planner(0, schedule)), schedule };
  }
  let compactRefusal: { plan: SolverPlan; schedule: TrainingSchedule } | undefined;
  if (useCompactFlopSchedule(game, serial, targetPotFraction)) {
    // Compact tables can fit within a budget that rules out serial f64.
    const candidates = threadedLanes(serial, boardCards, sharedMemory, hardwareConcurrency);
    if (game.betting.maxRaises === 1 && !serial.fits) candidates.push(0);
    for (const schedule of compactTrainingSchedules(game)) {
      for (const lanes of candidates) {
        const plan = checkedPlan(serial, planner(lanes, schedule));
        if (plan.fits) return { plan, schedule };
        if (!compactRefusal || plan.estimatedPeakBytes < compactRefusal.plan.estimatedPeakBytes) {
          compactRefusal = { plan, schedule };
        }
      }
    }
  }

  const plan = chooseSolverPlan(lanes => lanes === 0 ? serial : planner(lanes), boardCards, sharedMemory, hardwareConcurrency);
  if (!plan.fits && compactRefusal && compactRefusal.plan.estimatedPeakBytes < plan.estimatedPeakBytes) {
    return compactRefusal;
  }
  const wideFlop = useWideFlopSchedule(game);
  const runout = wideFlop && plan.fits ? runoutSchedule(plan.maximumPrivateRows) : null;
  if (runout) {
    // Keep older schedules at the lane count selected for their f64 tables.
    const schedules: TrainingSchedule[] = useSeededFlopSchedule(game, plan, targetPotFraction)
      ? ['wide-flop-seeded', runout] : [runout];
    for (const schedule of schedules) {
      const tables = checkedPlan(plan, planner(plan.workerThreads, schedule));
      if (tables.fits) return { plan: tables, schedule };
    }
  }
  return { plan, schedule: wideFlop ? 'wide-flop' : undefined };
}
