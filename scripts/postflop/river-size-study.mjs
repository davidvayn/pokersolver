// Cross the starting-street pot raise with each restored river action.
// Run only after exporting responses.json from lib/postflop/menu-audit.test.ts.
import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import { createHash } from 'node:crypto';
import { readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { pathToFileURL } from 'node:url';
import { gzipSync } from 'node:zlib';

const designs = [
  ['monotone-reference', [50, 38, 22, 1], 195, 10],
  ['spades', [51, 39, 19, 0], 195, 10],
  ['clubs', [40, 36, 30, 4], 120, 8],
  ['diamonds', [37, 33, 18, 13], 150, 10],
];
const additions = [
  ['small', 'bets', 3300], ['overbet', 'bets', 12500], ['pot-raise', 'raises', 10000],
];
export function design(input, fixedUpdates) {
  const reference = input.cases.find(c => c.id === 'turn-monotone');
  return designs.map(([id, board, depth, pot], index) => {
    const games = structuredClone(reference.games);
    for (const g of Object.values(games)) {
      g.board = board;
      g.stacks = [depth * 1000, depth * 1000];
      g.potBeforeStreet = pot * 1000;
      if (index > 1) g.ranges.forEach((rows, p) => rows.forEach((row, i) => {
        row.weight = [[0.3, 1, 0.45], [0.55, 0.25, 1]][p][i];
      }));
      for (const { comboKey } of g.ranges.flat()) {
        const hi = Math.floor((1 + Math.sqrt(1 + 8 * comboKey)) / 2);
        assert(!board.includes(hi) && !board.includes(comboKey - hi * (hi - 1) / 2));
      }
    }
    // The original game is also the common control, expanded for the 125% probe.
    const river = games.original.betting.streets[2];
    for (const bets of river.bets) bets.push({ kind: 'pot', basisPoints: 12500 });
    const diagnostics = [];
    for (const menu of ['root', 'raise']) {
      for (const [label, field, basisPoints] of additions) {
        const game = structuredClone(games[menu]);
        for (const grid of game.betting.streets[2][field]) {
          grid.push({ kind: 'pot', basisPoints });
          grid.sort((a,b) => a.basisPoints - b.basisPoints);
        }
        diagnostics.push({ id: menu + '-' + label, menu, game });
      }
    }
    return { id, family: 'deep-turn', split: index ? 'held-out' : 'reference',
      games, diagnostics, fixedUpdates, maxUpdates: fixedUpdates ? 512 : 2048 };
  });
}

export function summarize(spot, target) {
  const rows = [];
  for (const menu of ['root', 'raise']) {
    const base = spot.withinMenus?.[menu];
    const baseAttack = spot.expandedAttacks?.[menu];
    for (const d of [null, ...(spot.singleSizeDiagnostics ?? []).filter(d => d.menu === menu)]) {
      const solve = d ? d.restoredControl : base;
      const attack = d ? d.restoredPolicyOnCommonTree : baseAttack;
      const full = attack?.largerControlRows;
      const ready = attack?.status === 'measured' && attack.controlQualified && attack.candidateQualified;
      const added = full?.addedNashConvPercentPot;
      rows.push({
        menu, id: d?.id ?? menu, verdict: !ready || !Number.isFinite(added) ? 'unverified'
          : added <= 100 * target ? 'within-limit' : 'over-limit',
        qualified: solve?.status === 'qualified', controlQualified: attack?.controlQualified,
        iterations: solve?.snapshot?.iterations, gameKey: solve?.snapshot?.gameKey,
        ownNashConvPct: full?.restricted.nashConvPercentPot,
        expandedNashConvPct: full?.expanded.nashConvPercentPot,
        expandedGainsBb: full?.expanded.responseGainBb, addedNashConvPct: added,
        passiveAddedPct: attack?.checkCall?.addedNashConvPercentPot,
        isolatedAttackAddedPct: d?.restrictedAttack?.largerControlRows?.addedNashConvPercentPot,
        reductionOnCommonTreeBb: d && full && baseAttack?.largerControlRows
          ? baseAttack.largerControlRows.expanded.nashConvBb - full.expanded.nashConvBb : undefined,
        solveMs: solve?.nativeSolveMs, peakBytes: solve?.nativeIncrementalAllocatorPeakBytes,
        reason: attack?.reason ?? solve?.reason ?? d?.reason ?? spot.reason,
      });
    }
  }
  return { id: spot.id, split: spot.split, board: spot.board, rows };
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  const dir = process.argv[2];
  const input = JSON.parse(readFileSync(join(dir, 'responses.json')));
  const binary = 'postflop-core/target/release/examples/betting_menu_audit';
  const raw = [], groups = [];
  for (const [name, target, fixed] of [['quick', .02, false], ['standard', .005, false], ['fixed', .005, true], ['fixed-2048', .005, true]]) {
    const cases = design(input, fixed);
    if (name === 'fixed-2048') for (const c of cases) c.maxUpdates = 2048;
    if (name === 'standard' || name === 'fixed-2048') cases.reverse();
    for (const study of cases) {
      const config = { cases: [study], targetPotFraction: target };
      const result = spawnSync(binary, [], { input: JSON.stringify(config), encoding:'utf8', timeout:300000, maxBuffer:8*1024*1024 });
      assert.equal(result.status, 0, String(result.error ?? result.stderr));
      const report = JSON.parse(result.stdout);
      raw.push({name, config, report});
      const group = { name, target, ...summarize(report.cases[0], target) };
      groups.push(group);
      console.error(name, group.id, group.rows.map(row => row.addedNashConvPct?.toFixed(3) ?? '?').join(' '));
      writeFileSync(join(dir,'river-results.raw.json.gz'), gzipSync(JSON.stringify(raw)));
      writeFileSync(join(dir,'river-results.json'), JSON.stringify({
        schema:'deep-turn-river-restorations-v1', date:'2026-12-14',
        nativeSha256:createHash('sha256').update(readFileSync(binary)).digest('hex'),
        design:'Exact 3x3 weighted deals. Compare 33% bet, 125% bet, and pot raise separately on the river for both players. Identical common control per board and stopping schedule. Additional NashConv screens use larger-control rows. Fixed uses 512 updates. Fixed-2048 is a follow-up after a missed control, both use Standard limits and preserve misses.',
        groups,
      }, null, 2)+'\n');
    }
  }
}
