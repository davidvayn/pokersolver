import { describe, expect, it, vi } from 'vitest';
import { chooseSolverPlan, chooseWorkerPlan, decodeSolverPlan, type ComputeLanes, type SolverPlan } from './backend';
import { benchmarkGame } from './fixtures';
import type { TrainingSchedule } from './types';

const plan = (lanes: ComputeLanes, changes: Partial<SolverPlan> = {}): SolverPlan => ({
  schemaVersion: 1, gameKey: 'a'.repeat(64), estimatedPeakBytes: 100_000_000 + lanes * 5_000_000,
  memoryBudgetBytes: 512 * 1024 * 1024, fits: true, workerThreads: lanes,
  comboActionCellsUpperBound: 10_000_000, publicNodesUpperBound: 10_000, maximumPrivateRows: 100, ...changes,
});

describe('same-game bounded execution planning', () => {
  it.each([[5, true, 10], [4, false, 10], [4, true, 2], [4, true, NaN], [4, true, Infinity]])(
    'does not launch a pool for an ineligible environment (%s,%s,%s)', (board, shared, cores) => {
      const planner = vi.fn((lanes: ComputeLanes) => plan(lanes));
      expect(chooseSolverPlan(planner, board as number, shared as boolean, cores as number).workerThreads).toBe(0);
      expect(planner.mock.calls).toEqual([[0]]);
    }
  );
  it.each([{ comboActionCellsUpperBound: 10 }, { maximumPrivateRows: 2 }, { fits: false, estimatedPeakBytes: 1_000_000_000 }])(
    'keeps small or already-over-budget jobs serial without changing the game', changes => {
      const planner = vi.fn((lanes: ComputeLanes) => plan(lanes, changes));
      expect(chooseSolverPlan(planner, 3, true, 10).workerThreads).toBe(0);
      expect(planner).toHaveBeenCalledTimes(1);
    }
  );
  it('uses eight bounded compute lanes for large fitting work, four for smaller work', () => {
    expect(chooseSolverPlan(lanes => plan(lanes), 4, true, 10).workerThreads).toBe(8);
    expect(chooseSolverPlan(lanes => plan(lanes, { comboActionCellsUpperBound: 1_000_000 }), 3, true, 10).workerThreads).toBe(4);
    expect(chooseSolverPlan(lanes => plan(lanes), 4, true, 4).workerThreads).toBe(4);
  });
  it.each([
    [3, 1_999_999, 8, 4],
    [3, 2_000_000, 8, 8],
    [3, 2_387_392, 7, 4],
    [3, 3_999_999, 10, 8],
    [3, 4_000_000, 9, 8],
    [3, 4_000_000, 10, 10],
    [3, 9_549_568, 16, 10],
    [4, 2_387_392, 8, 4],
    [4, 4_999_999, 8, 4],
    [4, 5_000_000, 8, 8],
  ])('selects bounded lanes for %i cards, %i cells and %i cores', (board, cells, cores, expected) => {
    const planner = (lanes: ComputeLanes) => plan(lanes, { maximumPrivateRows: 8, comboActionCellsUpperBound: cells });
    expect(chooseSolverPlan(planner, board, true, cores).workerThreads).toBe(expected);
  });
  it('budgets ten lanes independently and keeps the existing fallback order', () => {
    for (const allowed of [8, 4, 0] as const) {
      const planner = vi.fn((lanes: ComputeLanes) => plan(lanes, {
        fits: lanes <= allowed, estimatedPeakBytes: lanes > allowed ? 600_000_000 : 200_000_000,
      }));
      expect(chooseSolverPlan(planner, 3, true, 10).workerThreads).toBe(allowed);
      expect(planner.mock.calls.map(([n]) => n)).toEqual([0, 10, 8, 4].slice(0, allowed === 8 ? 3 : 4));
    }
  });
  it('checks the full eight-lane flop layout before falling back to four under the same budget', () => {
    const planner = vi.fn((lanes: ComputeLanes) => plan(lanes, {
      maximumPrivateRows: 8, comboActionCellsUpperBound: 2_387_392,
      memoryBudgetBytes: 125_000_000, fits: lanes !== 8,
    }));
    expect(chooseSolverPlan(planner, 3, true, 8).workerThreads).toBe(4);
    expect(planner.mock.calls).toEqual([[0], [8], [4]]);
  });
  it('falls back to fewer lanes or serial, never smaller ranges or a larger budget', () => {
    expect(chooseSolverPlan(lanes => plan(lanes, lanes === 8 ? { fits: false, estimatedPeakBytes: 1_000_000_000 } : {}), 4, true, 10).workerThreads).toBe(4);
    const selected = chooseSolverPlan(lanes => plan(lanes, lanes ? { fits: false, estimatedPeakBytes: 1_000_000_000 } : {}), 4, true, 10);
    expect(selected).toEqual(plan(0));
  });
  it('rejects changed identities/budgets instead of guessing another strategy', () => {
    for (const changed of [{ gameKey: 'b'.repeat(64) }, { memoryBudgetBytes: 1_000_000_000 }]) {
      expect(() => chooseSolverPlan(lanes => plan(lanes, lanes ? changed : {}), 4, true, 10)).toThrow(/changed game or budget/);
    }
  });
});

describe('actual-layout reply validation', () => {
  it('decodes a plan and preserves an explicit typed core error', () => {
    expect(decodeSolverPlan(JSON.stringify({ ok: true, result: plan(4) }), 4)).toEqual(plan(4));
    expect(() => decodeSolverPlan(JSON.stringify({ ok: false, error: { code: 'tree-limit', message: 'incomplete' } }), 0)).toThrow('tree-limit: incomplete');
    expect(() => decodeSolverPlan(JSON.stringify({ ok: true, result: { ...plan(4), gameKey: ['a'.repeat(64)] } }), 4)).toThrow();
  });
  it.each([{ schemaVersion: 9 }, { gameKey: 'not-a-key' }, { workerThreads: 8 }, { fits: false },
    { estimatedPeakBytes: -1 }, { publicNodesUpperBound: 0 }, { maximumPrivateRows: 1327 }, { memoryBudgetBytes: 1 }])(
    'refuses malformed layout data (%j)', changes => {
      expect(() => decodeSolverPlan(JSON.stringify({ ok: true, result: { ...plan(4), ...changes } }), 4)).toThrow();
    }
  );
});

describe('worker training layout selection', () => {
  const options = { memoryBudgetBytes: 512 * 1024 * 1024, targetPotFraction: 0.005 };
  const game = benchmarkGame('flop-stress-deep-full');
  game.betting.maxRaises = 0;
  const bet = { kind: 'pot', basisPoints: 5000 } as const;
  game.betting.streets[2].bets = [[bet], [bet]];
  const layout = (lanes: ComputeLanes, estimatedPeakBytes: number, maximumPrivateRows = 1176) => plan(lanes, {
    estimatedPeakBytes, maximumPrivateRows, fits: estimatedPeakBytes <= options.memoryBudgetBytes,
  });

  it.each(['learned', 'conditioned'] as const)('preflights an explicit %s start without policy substitution', initialization => {
    const expected = `wide-flop-${initialization}` as const;
    const planner = vi.fn((lanes: ComputeLanes, schedule?: TrainingSchedule) =>
      layout(lanes, schedule === expected && lanes > 4 ? 600_000_000 : 450_000_000));
    expect(chooseWorkerPlan(planner, game, options, true, 10, initialization)).toEqual({
      plan: layout(4, 450_000_000), schedule: expected,
    });
    expect(chooseWorkerPlan(planner, game, options, false, 10, initialization).plan.workerThreads).toBe(0);
    const oversized = (lanes: ComputeLanes) => layout(lanes, 600_000_000);
    expect(chooseWorkerPlan(oversized, game, options, true, 10, initialization)).toMatchObject({
      plan: { fits: false }, schedule: expected,
    });
    expect(() => chooseWorkerPlan(planner, { ...game, board: [1, 2, 3, 4] }, options, true, 10, initialization))
      .toThrow(/eligible compact flop/);
  });

  it('tries selective threaded layouts when the classic serial tables exceed the budget', () => {
    const planner = vi.fn((lanes: ComputeLanes, schedule?: TrainingSchedule) =>
      layout(lanes, schedule === 'wide-flop-selective' && lanes === 8 ? 520_000_000 : 600_000_000));
    expect(chooseWorkerPlan(planner, game, options, true, 10)).toEqual({
      plan: layout(8, 520_000_000), schedule: 'wide-flop-selective',
    });
    expect(planner.mock.calls).toEqual([[0], [10, 'wide-flop-selective'], [8, 'wide-flop-selective']]);
  });

  it('selects compact storage for a low-SPR chart raise tree with asymmetric support', () => {
    const raised = benchmarkGame('flop-stress-deep-full');
    raised.ranges = [raised.ranges[0].slice(0, 130), raised.ranges[1].slice(0, 18)];
    raised.potBeforeStreet = 120_000;
    raised.stacks = [40_000, 40_000];
    raised.betting.maxRaises = 1;
    raised.betting.includeAllIn = true;
    const pot = (basisPoints: number) => ({ kind: 'pot', basisPoints } as const);
    raised.betting.streets = [
      { bets: [[pot(1000), pot(3300)], [pot(1000), pot(3300)]], raises: [[pot(1000)], [pot(1000)]] },
      { bets: [[bet], [bet]], raises: [[], []] },
      { bets: [[pot(7500)], [pot(7500)]], raises: [[], []] },
    ];
    const raisedLayout = (lanes: ComputeLanes, schedule?: TrainingSchedule) => ({
      ...layout(lanes, schedule === 'wide-flop-cycle' && lanes <= 8 ? 520_000_000 : 600_000_000, 130),
      comboActionCellsUpperBound: 9_952_556,
    });
    const planner = vi.fn(raisedLayout);
    expect(chooseWorkerPlan(planner, raised, options, true, 10)).toEqual({
      plan: raisedLayout(8, 'wide-flop-cycle'), schedule: 'wide-flop-cycle',
    });
    expect(planner.mock.calls).toEqual([
      [0], [10, 'wide-flop-learned'], [8, 'wide-flop-learned'], [4, 'wide-flop-learned'], [0, 'wide-flop-learned'],
      [10, 'wide-flop-cycle'], [8, 'wide-flop-cycle'],
    ]);
    const selectiveOnly = (lanes: ComputeLanes, schedule?: TrainingSchedule) =>
      raisedLayout(lanes, schedule === 'wide-flop-selective' ? 'wide-flop-cycle' : undefined);
    expect(chooseWorkerPlan(selectiveOnly, raised, options, true, 10).schedule).toBe('wide-flop-selective');
    planner.mockClear();
    expect(chooseWorkerPlan(planner, raised, options, false, 10)).toEqual({
      plan: raisedLayout(0, 'wide-flop-cycle'), schedule: 'wide-flop-cycle',
    });
    expect(planner.mock.calls).toEqual([[0], [0, 'wide-flop-learned'], [0, 'wide-flop-cycle']]);
  });

  it('reports the lowest available memory rejection for preview and start', () => {
    const planner = (lanes: ComputeLanes, schedule?: TrainingSchedule) =>
      layout(lanes, schedule === 'wide-flop-selective' ? 700_000_000 + lanes * 1_000_000 : 1_000_000_000);
    expect(chooseWorkerPlan(planner, game, options, true, 10)).toEqual({
      plan: layout(4, 704_000_000), schedule: 'wide-flop-selective',
    });
    expect(chooseWorkerPlan(planner, game, options, false, 10)).toEqual({
      plan: layout(0, 1_000_000_000), schedule: 'wide-flop',
    });
  });

  it('falls back to the existing schedule when compact storage exceeds the budget', () => {
    const planner = (lanes: ComputeLanes, schedule?: TrainingSchedule) =>
      layout(lanes, schedule === 'wide-flop-selective' ? 600_000_000 : 400_000_000);
    expect(chooseWorkerPlan(planner, game, options, true, 10)).toEqual({
      plan: layout(10, 400_000_000), schedule: 'wide-flop',
    });
  });

  it.each([[false, 0.005], [true, 0.001], [true, 0.01]] as const)(
    'preserves weighted training with shared memory %s and tolerance %s', (sharedMemory, targetPotFraction) => {
      const planner = vi.fn((lanes: ComputeLanes, _schedule?: TrainingSchedule) => layout(lanes, 400_000_000));
      expect(chooseWorkerPlan(planner, game, { ...options, targetPotFraction }, sharedMemory, 10)).toEqual({
        plan: layout(sharedMemory ? 10 : 0, 400_000_000), schedule: 'wide-flop',
      });
      expect(planner.mock.calls).toEqual(sharedMemory ? [[0], [10]] : [[0]]);
    },
  );

  it('plans both 32-hand trees with the same seeded schedule and a budgeted runout fallback', () => {
    const hands = Array.from({ length: 32 }, (_, i) => ({ comboKey: i, weight: 1 }));
    const medium = { ...game, board: [48, 37, 22], ranges: [hands, hands] } satisfies typeof game;
    for (const cells of [9_549_568, 15_915_840]) {
      for (const fits of [true, false]) {
        const planner = (lanes: ComputeLanes, schedule?: TrainingSchedule) => ({
          ...layout(lanes, schedule === 'wide-flop-seeded' && !fits ? 600_000_000 : 450_000_000, 32),
          comboActionCellsUpperBound: cells,
        });
        const selected = chooseWorkerPlan(planner, medium, options, true, 10);
        expect(selected.schedule).toBe(fits ? 'wide-flop-seeded' : 'wide-flop-runout');
        expect(selected.plan.workerThreads).toBe(10);
        expect(chooseWorkerPlan(planner, medium, options, false, 10).schedule).toBe('wide-flop-runout');
      }
    }
  });
  it('retains both the seeded and runout fallback at 256 hands', () => {
    const narrow = { ...game, ranges: [game.ranges[0].slice(0, 256), game.ranges[1].slice(0, 64)] } satisfies typeof game;
    for (const [seededBytes, schedule] of [[500_000_000, 'wide-flop-seeded'], [600_000_000, 'wide-flop-extended']] as const) {
      const planner = vi.fn((lanes: ComputeLanes, schedule?: TrainingSchedule) =>
        layout(lanes, schedule === 'wide-flop-seeded' ? seededBytes : 450_000_000, 256));
      const chosen = chooseWorkerPlan(planner, narrow, options, true, 10);
      expect(chosen.schedule).toBe(schedule);
      expect(chosen.plan.workerThreads).toBe(10);
      expect(planner.mock.calls).not.toContainEqual([10, 'wide-flop-selective']);
    }
  });

  it('rejects inconsistent selective plan data before trying another layout', () => {
    const planner = vi.fn((lanes: ComputeLanes) => ({
      ...layout(lanes, 1_000_000_000), gameKey: (lanes ? 'b' : 'a').repeat(64),
    }));
    expect(() => chooseWorkerPlan(planner, game, options, true, 10)).toThrow(/changed game or budget/);
    expect(planner).toHaveBeenCalledTimes(2);
  });
});
