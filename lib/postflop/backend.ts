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
  if (!serial.fits || boardCards === 5 || !sharedMemory
    || !Number.isSafeInteger(hardwareConcurrency) || hardwareConcurrency < 4
    || serial.maximumPrivateRows < 8 || serial.comboActionCellsUpperBound < 100_000) return serial;
  // A flop traverses both turn and river arrivals on every update.
  // Enough disjoint chance work is available at smaller widths than on turns.
  const eightLaneCells = boardCards === 3 ? 2_000_000 : 5_000_000;
  const lanes: ComputeLanes[] = hardwareConcurrency >= 8 && serial.comboActionCellsUpperBound >= eightLaneCells ? [8, 4] : [4];
  if (boardCards === 3 && hardwareConcurrency >= 10 && serial.comboActionCellsUpperBound >= 4_000_000) {
    lanes.unshift(10);
  }
  for (const count of lanes) {
    const plan = planner(count);
    if (plan.gameKey !== serial.gameKey || plan.memoryBudgetBytes !== serial.memoryBudgetBytes) {
      throw new Error('Solving-layout preflight changed game or budget');
    }
    if (plan.fits) return plan;
  }
  return serial;
}
