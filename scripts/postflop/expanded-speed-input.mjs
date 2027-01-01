/** Print an invocation for an isolated browser on the current production origin. */
import { readFileSync, readdirSync } from 'node:fs';
import { gunzipSync } from 'node:zlib';
import { parseArgs } from 'node:util';
import { initSync, postflop_request } from '../../lib/postflop/pkg/postflop_core.js';

const { values, positionals } = parseArgs({
  options: {
    learned: { type: 'boolean' },
    conditioned: { type: 'boolean' },
    repeats: { type: 'string', default: '1' },
    'timeout-ms': { type: 'string', default: '900000' },
  },
  allowPositionals: true,
});
if (values.learned && values.conditioned) throw new Error('Choose either --learned or --conditioned');
const initialization = values.conditioned ? 'conditioned' : values.learned ? 'learned' : undefined;
const repeats = Number(values.repeats);
const timeoutMs = Number(values['timeout-ms']);
if (!Number.isSafeInteger(repeats) || repeats < 1 || !Number.isSafeInteger(timeoutMs) || timeoutMs < 1 || timeoutMs > 2 ** 31 - 1) {
  throw new Error('Expected positive integer repeats and a valid browser timeout');
}

const sourceReceipt = 'expanded-full-range-studies-2026-12-31.json.gz';
const source = JSON.parse(gunzipSync(readFileSync(new URL(`../../data/postflop/${sourceReceipt}`, import.meta.url))));
if (source.schema !== 'deep-hu-expanded-v3' || source.pending !== false || source.error || source.rows.length !== 10) {
  throw new Error('Expected the completed ten-game expanded receipt');
}

const cases = new Map();
for (const row of source.rows) {
  const { setup, snapshot, game, metadata } = row;
  const read = setup.opponent?.evidence.profile;
  const caseId = `${setup.depth}-${setup.line}${read ? `-${read}` : ''}`;
  if (row.error || !snapshot?.quality.qualified || setup.expanded !== true || metadata.expanded !== true || cases.has(caseId)) {
    throw new Error(`Invalid source receipt for ${caseId}`);
  }
  cases.set(caseId, { row, game });
}

for (const depth of [100, 200]) {
  const { row, game } = cases.get(`${depth}-single`);
  const shallow = structuredClone(game);
  const effectiveStack = Math.min(...game.stacks);
  const remaining = 22_500;
  if (game.potBeforeStreet !== 5000 || game.unitsPerBb !== 1000 || game.betting.includeAllIn || game.stacks.some(s => s !== effectiveStack)) {
    throw new Error(`Expected equal-stack single-raised source at ${depth} BB`);
  }
  shallow.stacks = [remaining, remaining];
  for (const street of shallow.betting.streets) {
    for (const sizes of [...street.bets, ...street.raises]) {
      for (const size of sizes) {
        if (size.kind !== 'to') continue;
        if (size.chips !== effectiveStack) throw new Error('Expected an explicit effective shove target');
        size.chips = remaining;
      }
    }
  }
  cases.set(`25-single-${depth}`, { row, game: shallow });
}

const caseIds = positionals.length ? positionals : [...cases.keys()];
if (new Set(caseIds).size !== caseIds.length || caseIds.some(id => !cases.has(id))) {
  throw new Error(`Choose distinct case IDs from ${[...cases.keys()].join(', ')}`);
}

initSync({ module: readFileSync(new URL('../../lib/postflop/pkg/postflop_core_bg.wasm', import.meta.url)) });
const fixtures = caseIds.map(caseId => {
  const { row, game } = cases.get(caseId);
  const { setup, snapshot, solveMs, options, metadata } = row;
  const inspection = JSON.parse(postflop_request(JSON.stringify({ schemaVersion: 1, op: 'inspect', game })));
  if (!inspection.ok) throw new Error(`${caseId} ${inspection.error.message}`);
  const expectedGameKey = inspection.result.gameKey;
  const comboCounts = game.ranges.map(range => range.length);
  if ((game === row.game) !== (expectedGameKey === snapshot.gameKey) ||
      comboCounts.some((count, seat) => count !== metadata.availableCombos[seat] || count !== metadata.usedCombos[seat] ||
        count !== inspection.result.canonicalGame.ranges[seat].length)) {
    throw new Error(`Source identity or support mismatch for ${caseId}`);
  }
  return {
    game, options, caseId, setup, expectedGameKey, comboCounts, stacks: game.stacks,
    sourceGameKey: snapshot.gameKey, sourceStrategyKey: snapshot.strategyKey, sourceSolveMs: solveMs,
  };
});

const chunks = new URL('../../.next/static/chunks/', import.meta.url);
const workers = readdirSync(chunks).filter(file => file.endsWith('.js') &&
  readFileSync(new URL(file, chunks), 'utf8').includes('Expanded audit failed'));
if (workers.length !== 1) throw new Error('Expected one postflop worker in the current production build');
const solverUrl = `/_next/static/chunks/${workers[0]}`;
const benchmark = readFileSync(new URL('./expanded-speed.js', import.meta.url), 'utf8');
process.stdout.write(`${benchmark}\nvoid globalThis.benchmarkExpandedSpeed(${JSON.stringify({
  solverUrl, sourceReceipt, fixtures, repeats, timeoutMs, initialization,
})});\n`);
