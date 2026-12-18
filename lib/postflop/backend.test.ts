import { describe, expect, it, vi } from 'vitest';
import { chooseSolverPlan, decodeSolverPlan, type ComputeLanes, type SolverPlan } from './backend';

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
