/** Generate the repeatable browser command for the current production build.
 * Pass --expanded to include adaptive bets and raises. Omit it for v2.
 * Run the output with the isolated benchmark browser on that build's origin.
 */
import { readFileSync, readdirSync } from 'node:fs';

const chunks = '.next/static/chunks';
const scripts = readdirSync(chunks).filter(file => file.endsWith('.js'));
function worker(marker) {
  const matches = scripts.filter(file => readFileSync(`${chunks}/${file}`, 'utf8').includes(marker));
  if (matches.length !== 1) throw new Error(`Expected one production worker containing "${marker}". Rebuild or check the bundle markers.`);
  return `/_next/static/chunks/${matches[0]}`;
}

if (process.argv.slice(2).some(arg => arg !== '--expanded')) throw new Error('Expected only --expanded or no arguments');
const expanded = process.argv.includes('--expanded');
const options = {
  expanded,
  setupUrl: worker('The exact combo has no weight'),
  solverUrl: worker('Expanded audit failed'),
  setups: [
    ...['single', 'threeBet', 'fourBet', 'fiveBet'].flatMap(line =>
      [100, 200].map(depth => ({ depth, line, board: 'Ac Jd 7h' }))),
    { depth: 200, line: 'threeBet', board: 'Ac Jd 7h', opponent: { seat: 0, evidence: { profile: 'lag' } } },
    // Exercise the wider single-raised branch with a different board and a wider button.
    ...(expanded ? [
      { depth: 200, line: 'single', board: '2h 2d 2c', opponent: { seat: 1, evidence: { profile: 'lag' } } },
    ] : []),
  ],
};
const benchmark = readFileSync('scripts/postflop/deep-benchmark.js', 'utf8');
process.stdout.write(`${benchmark}\nvoid globalThis.benchmarkDeepStudies(${JSON.stringify(options)});\n`);
