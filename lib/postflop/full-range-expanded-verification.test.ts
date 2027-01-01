import { readFileSync } from 'node:fs';
import { beforeAll, describe, expect, it } from 'vitest';
import { buildDeepSetup, type DeepSetupInput } from './deep-setup';
import { verifyFullRangeExpandedQualification } from './full-range-verification';
import { LiveRanges } from './live-ranges';
import * as wasm from './pkg/postflop_core.js';
import { testOptions, testSnapshot, testView } from './test-support';
import type { CoreReply, PostflopGameSpec, RiverSnapshot, RiverView } from './types';

beforeAll(() => wasm.initSync({ module: readFileSync('lib/postflop/pkg/postflop_core_bg.wasm') }));

function inspect(game: PostflopGameSpec, path: string[]) {
  const reply = JSON.parse(wasm.postflop_request(JSON.stringify({
    schemaVersion: 1, op: 'replay', game, events: path.map(id => ({ kind: 'action', id })),
  }))) as CoreReply;
  if (!reply.ok) throw new Error(reply.error.message);
  return reply.result;
}

function receipt(zeroCheck = false, line: DeepSetupInput['line'] = 'fourBet') {
  const input: DeepSetupInput = { depth: 200, line, board: 'Ac Jd 7h', expanded: true };
  const prepared = buildDeepSetup(input);
  const { game, metadata } = prepared;
  const options = { ...testOptions };
  const inspection = inspect(game, []);
  const pot = metadata.potBb;
  const gap = pot * options.targetPotFraction;
  // Rule states come from WASM. Synthetic strategies exercise the receipt verifier in isolation.
  const sample = testSnapshot(game, options);
  const snapshot: RiverSnapshot = {
    ...sample, algorithm: 'exact-flop-turn-river-dcfr-1.5-0-2-f64-v1', gameKey: inspection.gameKey,
    quality: { ...sample.quality, profileValueBb: [0, pot], bestResponseValueBb: [gap, pot],
      responseGainBb: [gap, 0], nashConvBb: gap, exploitabilityBb: gap / 2, attainedPotFraction: gap / pot },
  };
  let nodeId = 0;
  const actionViews: RiverView[] = [];
  function decision(path: string[], previous: RiverView[]) {
    const { state, actions } = path.length ? inspect(game, path) : inspection;
    const ranges = new LiveRanges(game);
    let reachProbability = 1;
    for (const [index, parent] of previous.entries()) {
      const actionIndex = parent.actions.findIndex(action => action.id === path[index]);
      reachProbability *= parent.rows.reduce((sum, row) => sum + row.posteriorWeight * row.probabilities[actionIndex], 0);
      ranges.observe(parent, path[index]);
    }
    const seat = state.toAct!;
    const posterior = new Map(ranges.publicRanges()[seat].map(row => [row.comboKey, row.weight]));
    const rows: RiverView['rows'] = game.ranges[seat].map(({ comboKey }, rowIndex) => {
      const masses = actions.map((_, index) => zeroCheck && path.length === 0 && index === 0 ? 0 : 1 + (rowIndex + index) % 3);
      const total = masses.reduce((sum, mass) => sum + mass, 0);
      return { comboKey, posteriorWeight: posterior.get(comboKey) ?? 0, probabilities: masses.map(mass => mass / total),
        actionEvBb: actions.map(() => 0), policyEvBb: 0 };
    });
    const view: RiverView = {
      ...testView(game), gameKey: snapshot.gameKey, state, actions, path, rows, nodeId: nodeId++,
      reachProbability, zeroReach: reachProbability === 0,
    };
    if (path.length) actionViews.push(view);
    for (const action of actions) {
      if ((!path.length && action.kind === 'check') || (action.target !== null && !action.allIn)) {
        decision([...path, action.id], [...previous, view]);
      }
    }
    return view;
  }
  const view = decision([], []);
  const verify = () => verifyFullRangeExpandedQualification(input, prepared, options, snapshot, inspection, view, actionViews);
  return { prepared, snapshot, view, actionViews, verify };
}

describe('expanded full-range receipts', () => {
  it('verifies both players’ opening and raise paths on the exact weighted game', () => {
    const { prepared, actionViews, verify } = receipt();
    expect(new Set(actionViews.filter(view => view.state.raises === 1).map(view => view.state.toAct))).toEqual(new Set([0, 1]));
    expect(verify().comboCounts).toEqual(prepared.metadata.usedCombos);
  });

  it('verifies legal paths even when the frozen profile gives them zero reach', () => {
    const { actionViews, verify } = receipt(true);
    expect(actionViews.filter(view => view.path[0] === 'check').every(view => view.zeroReach)).toBe(true);
    expect(verify().compatibleMass).toBeGreaterThan(0);
  });

  it('verifies the single-raised game’s explicit flop shoves and later street grids', () => {
    const { prepared, actionViews, verify } = receipt(false, 'single');
    const { game } = prepared;
    expect(game.betting.includeAllIn).toBe(false);
    expect(new Set(actionViews.filter(view => view.actions.some(action => action.kind === 'raise' && action.allIn))
      .map(view => view.state.toAct))).toEqual(new Set([0, 1]));
    expect(verify().comboCounts).toEqual(prepared.metadata.usedCombos);
    game.betting.streets[1].raises[0] = [{ kind: 'to', chips: game.stacks[0] }];
    expect(verify).toThrow(/expanded betting grid/);
  });

  it('rejects an incomplete view record or a strategy key from another solve', () => {
    const { snapshot, actionViews, verify } = receipt();
    const removed = actionViews.pop()!;
    expect(verify).toThrow(/missing expanded path/);
    actionViews.push(removed);
    removed.strategyKey = snapshot.gameKey;
    expect(verify).toThrow(/view identity/);
  });

  it('rejects an altered raise target or posterior after a raise', () => {
    const { actionViews, verify } = receipt();
    const facingBet = actionViews.find(view => view.actions.some(action => action.kind === 'raise' && !action.allIn))!;
    const action = facingBet.actions.find(action => action.kind === 'raise' && !action.allIn)!;
    const original = { ...action };
    action.target = action.target! + 1;
    action.id = `wager:${action.target}`;
    expect(verify).toThrow(/view geometry/);
    Object.assign(action, original);

    const afterRaise = actionViews.find(view => view.state.raises === 1)!;
    const change = afterRaise.rows[0].posteriorWeight / 2;
    expect(change).toBeGreaterThan(0);
    afterRaise.rows[0].posteriorWeight -= change;
    afterRaise.rows[1].posteriorWeight += change;
    expect(verify).toThrow(/expanded posterior/);
  });

  it('rejects a missing raise grid even when the root shows the same bet sizes', () => {
    const { prepared, verify } = receipt();
    prepared.game.betting.streets[0].raises[1] = [];
    expect(verify).toThrow(/expanded betting grid/);
  });
});
