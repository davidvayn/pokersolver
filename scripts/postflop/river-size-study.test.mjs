import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { gunzipSync } from 'node:zlib';
import { design, summarize } from './river-size-study.mjs';

const path = name => new URL('../../data/postflop/' + name, import.meta.url);
const receipt = JSON.parse(readFileSync(path('river-sizes-2026-12-14.json')));
const raw = JSON.parse(gunzipSync(readFileSync(path('river-sizes-2026-12-14.raw.json.gz'))));

test('every single-size attack leaves both weighted ranges, wagers, and all earlier choices intact', () => {
  assert.equal(raw.length, 16);
  assert.equal(new Set(raw.map(r => r.name + '/' + r.config.cases[0].id)).size, 16);
  for (const { config, report } of raw) {
    const [spot] = config.cases;
    assert.equal(spot.diagnostics.length, 6);
    assert.equal(report.cases[0].commonControl.snapshot.gameKey, report.cases[0].withinMenus.original.snapshot.gameKey);
    for (const { game, menu, id } of spot.diagnostics) {
      const expected = structuredClone(spot.games[menu]);
      const field = id.endsWith('pot-raise') ? 'raises' : 'bets';
      const basisPoints = field === 'raises' ? 10000 : id.endsWith('small') ? 3300 : 12500;
      for (const grid of expected.betting.streets[2][field]) {
        grid.push({ kind:'pot', basisPoints });
        grid.sort((a,b) => a.basisPoints - b.basisPoints);
      }
      assert.deepEqual(game, expected);
    }
  }
});

test('the original sizing template is not mutated and each group derives from frozen observations', () => {
  const original = structuredClone(raw[0].config.cases[0]);
  original.id = 'turn-monotone';
  for (const bets of original.games.original.betting.streets[2].bets) bets.pop();
  const input = { cases:[original] }, copy = structuredClone(input);
  const designs = design(input, false);
  assert.deepEqual(input, copy);
  raw.forEach(({ name, config, report }, i) => {
    const c = report.cases[0];
    assert.deepEqual(config.cases[0].games, designs.find(d => d.id === c.id).games);
    const target = config.targetPotFraction;
    const group = {name, target, ...summarize(c, target)};
    assert.deepEqual(JSON.parse(JSON.stringify(group)), receipt.groups[i]);
    for (const row of group.rows) {
      if (c.fixedUpdates) assert.equal(row.iterations, c.maxUpdates);
      if (!row.qualified || !row.controlQualified) assert.equal(row.verdict, 'unverified');
      else assert.equal(row.verdict, row.addedNashConvPct <= 100 * target ? 'within-limit' : 'over-limit');
    }
  });
});
