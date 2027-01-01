/** Generate the repeatable browser command for the current production build.
 * Run the output with the isolated benchmark browser on that build's origin.
 * Only the game parameters, frozen river root and trial count are reused.
 */
import { readFileSync, readdirSync } from 'node:fs';
import { gunzipSync } from 'node:zlib';

const report = JSON.parse(gunzipSync(readFileSync('data/postflop/deep-studies-2026-12-31.json.gz')));
const chunks = '.next/static/chunks';
const scripts = readdirSync(chunks).filter(file => file.endsWith('.js'));
function worker(marker) {
  const matches = scripts.filter(file => readFileSync(`${chunks}/${file}`, 'utf8').includes(marker));
  if (matches.length !== 1) throw new Error(`Expected one production worker containing "${marker}". Rebuild or check the bundle markers.`);
  return `/_next/static/chunks/${matches[0]}`;
}

const options = {
  setupUrl: worker('The exact combo has no weight'),
  solverUrl: worker('Expanded audit failed'),
  decisionUrl: worker('a replay of this game'),
  setups: report.rows.filter(row => row.trial === 1).map(row => row.setup),
  repeats: Math.max(...report.rows.map(row => row.trial)),
  river: report.river.input,
};
const benchmark = readFileSync('scripts/postflop/deep-benchmark.js', 'utf8');
process.stdout.write(`${benchmark}\nvoid globalThis.benchmarkDeepStudies(${JSON.stringify(options)});\n`);
