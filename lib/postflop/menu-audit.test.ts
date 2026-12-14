import { readFileSync, writeFileSync } from 'node:fs';
import { describe, expect, it } from 'vitest';
import benchmark from '@/data/postflop/benchmark-v1.json';
import { chooseSolverPlan, decodeSolverPlan } from './backend';
import { benchmarkGame } from './fixtures';
import { applyBettingMenu, type BettingMenu } from './menus';
import { exactRange } from './study';
import type { PostflopGameSpec } from './types';
import * as wasm from './pkg/postflop_core.js';

const menus = ['original', 'wide', 'root', 'raise'] as const;
const options = { targetPotFraction: 0.005, memoryBudgetBytes: 2_000_000_000 };

function variants(game: PostflopGameSpec) {
  return Object.fromEntries(menus.map(menu => [menu, applyBettingMenu(game, menu)])) as Record<BettingMenu, PostflopGameSpec>;
}

// Fixed before observing results. These are independently specified small
// weighted games, never substitutions for the full benchmark populations.
function responseCases() {
  const cases = [
    { id: 'turn-rainbow', split: 'development', family: 'rainbow', stacks: 18, pot: 4,
      oop: 'AhKh,9s9c:0.5,6s5s:0.2', ip: 'AhQh:0.4,KhKd,JsTs:0.75' },
    { id: 'turn-paired', split: 'held-out', family: 'paired', stacks: 24, pot: 12,
      oop: 'AcAd,Qs9s:0.3,7h6h:0.6', ip: 'AcJd:0.25,KdKh,6h5d:0.5' },
    { id: 'turn-monotone', split: 'held-out', family: 'deep', stacks: 195, pot: 10,
      oop: 'KhQh,9c9s:0.6,8d7d:0.2', ip: 'KhKs:0.8,AcQd,8s7s:0.4' },
    { id: 'river-rainbow', split: 'control', family: 'unchanged', stacks: 18, pot: 4,
      oop: 'AhKh,9s9c:0.5,6s5s:0.2', ip: 'AhQh:0.4,KhKd,JsTs:0.75' },
  ];
  return cases.map(({ id, split, family, stacks, pot, oop, ip }) => {
    const game = benchmarkGame(id);
    game.ranges = [exactRange(oop), exactRange(ip)];
    game.stacks = [stacks * 1000, stacks * 1000];
    game.potBeforeStreet = pot * 1000;
    game.betting.maxRaises = 1;
    for (const grid of game.betting.streets) for (const bets of grid.bets) bets.splice(2);
    const games = variants(game);
    const diagnostics = [];
    if (game.board.length === 4) {
      const afterCheck = structuredClone(games.root);
      afterCheck.betting.streets[1].bets[1].unshift({ kind: 'pot', basisPoints: 3300 });
      const river = structuredClone(games.root);
      for (const bets of river.betting.streets[2].bets) bets.unshift({ kind: 'pot', basisPoints: 3300 });
      diagnostics.push(
        { id: 'ip-turn-small', menu: 'root', game: afterCheck },
        { id: 'river-small', menu: 'root', game: river },
        { id: 'turn-pot-raise', menu: 'root', game: games.raise },
      );
    }
    return { id, family, split, games, diagnostics, maxUpdates: 512 };
  });
}

describe('betting menu audit inputs', () => {
  it('preserves the private support, root history and original benchmark on all 96 inputs', () => {
    wasm.initSync({ module: readFileSync('lib/postflop/pkg/postflop_core_bg.wasm') });
    const fixtures = [];
    const plans = [];
    for (const { id } of benchmark.cases) {
      const original = benchmarkGame(id);
      const games = variants(original);
      expect(games.original).toEqual(benchmarkGame(id));
      for (const menu of menus) {
        const game = games[menu];
        expect({ ...game, betting: original.betting }).toEqual(original);
        if (original.board.length === 5 || id.endsWith('facing-short')) expect(game).toEqual(original);
        const encoded = JSON.stringify({ game, options });
        const plan = chooseSolverPlan(lanes => decodeSolverPlan(wasm.postflop_solver_plan(encoded, lanes), lanes),
          game.board.length, true, 10);
        plans.push({ id, menu, ...plan });
        fixtures.push({ id: id + '/' + menu, frozen: menu === 'original', game, gameKey: plan.gameKey });
      }
    }
    expect(plans).toHaveLength(96);
    const cases = responseCases();
    for (const { games } of cases) {
      const { board, ranges } = games.original;
      for (const range of ranges) {
        expect(range).toHaveLength(3);
        for (const { comboKey } of range) {
          const high = Math.floor((1 + Math.sqrt(1 + 8 * comboKey)) / 2);
          expect(board).not.toContain(high);
          expect(board).not.toContain(comboKey - high * (high - 1) / 2);
        }
      }
    }
    // Keep exact benchmark ranges in separate, explicitly bounded attacks.
    // A native refusal is retained even if the browser can solve the menu.
    const stress = ['flop-stress-deep-full', 'turn-stress-deep-full', 'flop-connected'].map(id => {
      const games = variants(benchmarkGame(id));
      const street = games.root.board.length - 3;
      const restored = structuredClone(games.root);
      const opponent = 1 - restored.toAct;
      const size = games.original.betting.streets[street].bets[opponent][0];
      restored.betting.streets[street].bets[opponent].unshift(size);
      return { id, games, family: 'benchmark', split: 'stress',
        diagnostics: [{ id: 'after-check-small', menu: 'root', game: restored }] };
    });
    const dir = process.env.POSTFLOP_MENU_OUTPUT;
    if (dir) {
      writeFileSync(dir + '/plans.json', JSON.stringify(plans));
      writeFileSync(dir + '/fixtures.json', JSON.stringify(fixtures));
      writeFileSync(dir + '/responses.json', JSON.stringify({ cases: [...cases, ...stress], targetPotFraction: options.targetPotFraction }));
      // Separate exploratory follow-up after the 512-update deep river-small
      // control missed Standard. Retain the original split and missed run.
      const extended = cases.map(c => {
        const diagnostics = [...c.diagnostics];
        if (c.games.raise.board.length === 4) {
          for (const diag of c.diagnostics.slice(0, 2)) {
            const game = structuredClone(c.games.raise);
            game.betting.streets.forEach((street, i) => { street.bets = diag.game.betting.streets[i].bets; });
            diagnostics.push({ id: 'raise-' + diag.id, menu: 'raise', game });
          }
        }
        return { ...c, diagnostics, maxUpdates: 2048 };
      });
      for (const targetPotFraction of [0.005, 0.02]) {
        writeFileSync(dir + '/extended-' + targetPotFraction + '.json', JSON.stringify({ cases: extended, targetPotFraction }));
      }
    }
  });
});
