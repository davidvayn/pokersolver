import { readFileSync } from 'node:fs';
import { beforeAll, describe, expect, it } from 'vitest';
import { comboKey } from '@/lib/cards';
import { chooseWorkerPlan, decodeSolverPlan } from './backend';
import { buildDeepSetup } from './deep-setup';
import { buildFullRangeExpansion } from './full-range-expansion';
import * as wasm from './pkg/postflop_core.js';
import { deepStudyBudget } from './session';
import type { CoreEvent, CoreReply, CoreStreetGrid, PostflopGameSpec } from './types';

const grid = (basisPoints: number): CoreStreetGrid => ({
  bets: [[{ kind: 'pot', basisPoints }], [{ kind: 'pot', basisPoints }]], raises: [[], []],
});

function setup(pot = 5000, stack = 97_500): PostflopGameSpec {
  return {
    schemaVersion: 1, unitsPerBb: 1000, board: [48, 37, 22], potBeforeStreet: pot, stacks: [stack, stack],
    streetBets: [0, 0], toAct: 0, acted: [false, false], lastFullRaise: 1000, raises: 0,
    ranges: [[{ comboKey: comboKey(50, 51), weight: 0.7 }], [{ comboKey: comboKey(44, 45), weight: 0.13 }]],
    betting: { minBet: 1000, maxRaises: 0, includeAllIn: true, streets: [grid(3300), grid(5000), grid(7500)] },
    payoff: { kind: 'rake-free' },
  };
}

function replay(game: PostflopGameSpec, path: string[] = []) {
  const events = path.map((id): CoreEvent => id.startsWith('card:')
    ? { kind: 'card', card: Number(id.slice(5)) } : { kind: 'action', id });
  const response = JSON.parse(wasm.postflop_request(JSON.stringify({ schemaVersion: 1, op: 'replay', game, events }))) as CoreReply;
  if (!response.ok) throw new Error(response.error.message);
  return response.result;
}

const deepSpots = (['single', 'threeBet', 'fourBet', 'fiveBet'] as const).flatMap(line =>
  ([100, 200] as const).map(depth => ({ line, depth })));

describe('full-range flop sizing', () => {
  beforeAll(() => wasm.initSync({ module: readFileSync('lib/postflop/pkg/postflop_core_bg.wasm') }));

  // Boundary cases from the chart-width sweep. Use production setup and the
  // real WASM preflight, without allocating several GiB of training tables.
  it.each([
    { board: 'Jc 6d 2c', lag: false, counts: [794, 1016], raise: 5000 },
    { board: '2h 2d 2c', lag: true, counts: [831, 1149], raise: 3333 },
  ])('fits all supported combos on $board with the selected raise', ({ board, lag, counts, raise }) => {
    const { game, metadata } = buildDeepSetup({
      depth: 200, line: 'single', board, expanded: true,
      opponent: lag ? { seat: 1, evidence: { profile: 'lag' } } : undefined,
    });
    expect(metadata.usedCombos).toEqual(counts);
    expect(game.betting.streets[0].raises[0]).toContainEqual({ kind: 'pot', basisPoints: raise });
    const options = { targetPotFraction: 0.005, memoryBudgetBytes: deepStudyBudget(metadata) };
    const { plan, schedule } = chooseWorkerPlan((lanes, trainingSchedule) =>
      decodeSolverPlan(wasm.postflop_solver_plan(JSON.stringify({ game, options, trainingSchedule }), lanes), lanes),
    game, options, true, 10);
    expect(schedule).toBe('wide-flop-selective');
    expect(plan).toMatchObject({ fits: true, workerThreads: 10, maximumPrivateRows: Math.max(...counts) });
  });

  it.each([
    [100, 'single', 'wide-flop-cycle'],
    [200, 'single', 'wide-flop-selective'],
    [200, 'threeBet', 'wide-flop-active'],
    [100, 'fiveBet', 'wide-flop-learned'],
  ] as const)('uses the measured schedule at %i BB in a %s game', (depth, line, expected) => {
    const { game, metadata } = buildDeepSetup({ depth, line, board: 'Ac Jd 7h', expanded: true });
    const options = { targetPotFraction: 0.005, memoryBudgetBytes: deepStudyBudget(metadata) };
    const { plan, schedule } = chooseWorkerPlan((lanes, trainingSchedule) =>
      decodeSolverPlan(wasm.postflop_solver_plan(JSON.stringify({ game, options, trainingSchedule }), lanes), lanes),
    game, options, true, 10);
    expect(schedule).toBe(expected);
    expect(plan.fits).toBe(true);
  });

  it('falls back to the same cycle game if the active cache exceeds the budget', () => {
    const { game, metadata } = buildDeepSetup({ depth: 100, line: 'fourBet', board: 'Ac Jd 7h', expanded: true });
    const options = { targetPotFraction: 0.005, memoryBudgetBytes: deepStudyBudget(metadata) };
    const serial = (trainingSchedule: 'wide-flop-active' | 'wide-flop-cycle') =>
      decodeSolverPlan(wasm.postflop_solver_plan(JSON.stringify({ game, options, trainingSchedule }), 0), 0);
    const cycle = serial('wide-flop-cycle');
    const active = serial('wide-flop-active');
    expect(active.gameKey).toBe(cycle.gameKey);
    expect(active.estimatedPeakBytes).toBeGreaterThan(cycle.estimatedPeakBytes);
    options.memoryBudgetBytes = cycle.estimatedPeakBytes;
    const selected = chooseWorkerPlan((lanes, trainingSchedule) =>
      decodeSolverPlan(wasm.postflop_solver_plan(JSON.stringify({ game, options, trainingSchedule }), lanes), lanes),
    game, options, false, 1);
    expect(selected.schedule).toBe('wide-flop-cycle');
    expect(selected.plan).toMatchObject({ gameKey: cycle.gameKey, fits: true, workerThreads: 0 });
  });

  it.each(deepSpots)('keeps every exact combo and the three original bet sizes in the $depth BB $line game', ({ depth, line }) => {
    const input = buildDeepSetup({ depth, line, board: 'Ac Jd 7h' }).game;
    const base = structuredClone(input);
    const { game, additions } = buildFullRangeExpansion(input);
    const { betting, ...root } = game;
    const { betting: original, ...originalRoot } = base;
    expect(root).toEqual(originalRoot);
    expect(input).toEqual(base);
    expect(game.ranges).toBe(input.ranges);
    expect(betting.maxRaises).toBe(1);
    expect(betting.includeAllIn).toBe(line !== 'single');
    expect(additions.map(({ actor, kind }) => [actor, kind])).toEqual([[0, 'bet'], [1, 'bet'], [0, 'raise'], [1, 'raise']]);
    for (const [street, sizes] of betting.streets.entries()) {
      for (const seat of [0, 1] as const) {
        expect(sizes.bets[seat]).toContainEqual(original.streets[street].bets[seat][0]);
        if (street > 0) expect(sizes.raises[seat]).toEqual([]);
      }
    }
  });

  it('matches chip-exact nonjam and all-in flop actions on both sides and caps the first raise', () => {
    const { game, additions, actions, allInRaiseActions } = buildFullRangeExpansion(setup());
    expect(additions).toEqual([
      { actor: 0, kind: 'bet', basisPoints: 15_000 }, { actor: 1, kind: 'bet', basisPoints: 15_000 },
      { actor: 0, kind: 'raise', basisPoints: 5000 }, { actor: 1, kind: 'raise', basisPoints: 5000 },
    ]);
    expect(actions.map(({ path, target }) => [path, target])).toEqual([
      [[], 7500], [['check'], 7500],
      [['wager:1650'], 5800], [['wager:7500'], 17_500],
      [['check', 'wager:1650'], 5800], [['check', 'wager:7500'], 17_500],
    ]);
    expect(allInRaiseActions.map(({ path, target }) => [path, target])).toEqual([
      [['wager:1650'], 97_500], [['wager:7500'], 97_500],
      [['check', 'wager:1650'], 97_500], [['check', 'wager:7500'], 97_500],
    ]);
    for (const action of [...actions, ...allInRaiseActions]) {
      const result = replay(game, action.path);
      expect(result.state.toAct).toBe(action.actor);
      expect(result.actions).toContainEqual({ id: action.actionId, target: action.target,
        kind: 'kind' in action ? action.kind : 'raise', allIn: !('kind' in action) });
    }
    expect(replay(game, ['wager:1650', 'wager:5800']).actions.map(({ id }) => id)).toEqual(['fold', 'call']);
  });

  it('keeps original single-raised turn and river responses and opening shoves after stacks change', () => {
    const base = setup();
    const { game } = buildFullRangeExpansion(base);
    const turn = ['wager:1650', 'call', 'card:0'];
    const river = [...turn, 'wager:4150', 'call', 'card:4'];
    for (const path of [turn, [...turn, 'check'], [...turn, 'wager:4150'], river, [...river, 'check'], [...river, 'wager:12450']]) {
      const original = replay(base, path);
      const expanded = replay(game, path);
      expect(expanded.state).toEqual(original.state);
      expect(expanded.actions).toEqual(original.actions);
    }
    expect(replay(game, turn).actions).toContainEqual({ id: 'wager:95850', target: 95_850, kind: 'bet', allIn: true });
    expect(replay(game, river).actions).toContainEqual({ id: 'wager:91700', target: 91_700, kind: 'bet', allIn: true });
  });

  it('keeps the original later-street sizing with implicit all-in raises in a 3-bet pot', () => {
    const base = setup(20_000, 90_000);
    const { game } = buildFullRangeExpansion(base);
    expect(game.betting.streets.slice(1)).toEqual(base.betting.streets.slice(1));
    const path = ['check', 'check', 'card:0', 'wager:10000'];
    expect(replay(base, path).actions.map(({ id }) => id)).toEqual(['fold', 'call']);
    expect(replay(game, path).actions).toContainEqual({ id: 'wager:90000', target: 90_000, kind: 'raise', allIn: true });
  });

  it('uses 33.33% raises only above the single-raised row limit and drops below-minimum targets', () => {
    const base = setup();
    const available = Array.from({ length: 52 }, (_, card) => card).filter(card => !base.board.includes(card));
    const rows = available.flatMap((a, index) => available.slice(index + 1).map(b => ({ comboKey: comboKey(a, b), weight: 1 })));
    const atLimit = buildFullRangeExpansion({ ...base, ranges: [rows.slice(0, 905), rows.slice(0, 905)] });
    const above = buildFullRangeExpansion({ ...base, ranges: [rows.slice(0, 906), rows.slice(0, 905)] });
    expect(atLimit.additions.filter(({ kind }) => kind === 'raise').map(({ basisPoints }) => basisPoints)).toEqual([5000, 5000]);
    expect(above.actions.filter(({ kind }) => kind === 'raise').map(({ path, target }) => [path, target])).toEqual([
      [['wager:1650'], 4416], [['check', 'wager:1650'], 4416],
    ]);
    const expanded = { ...above.game, ranges: base.ranges };
    expect(replay(expanded, ['wager:1650']).actions.map(({ id }) => id)).toEqual(['fold', 'call', 'wager:4416', 'wager:97500']);
    expect(replay(expanded, ['wager:7500']).actions.map(({ id }) => id)).toEqual(['fold', 'call', 'wager:97500']);
  });

  it('retains genuine short all-ins when shallow stacks cannot support a regular raise', () => {
    const { game, additions, actions, allInRaiseActions } = buildFullRangeExpansion(setup(5000, 1651));
    expect(additions.every(({ kind }) => kind === 'bet')).toBe(true);
    expect(actions.every(({ kind }) => kind === 'bet')).toBe(true);
    expect(allInRaiseActions.map(({ target }) => target)).toEqual([1651, 1651, 1651, 1651]);
    for (const { path, actionId, target } of allInRaiseActions) {
      expect(replay(game, path).actions).toContainEqual({ id: actionId, kind: 'raise', allIn: true, target });
    }
  });
});
