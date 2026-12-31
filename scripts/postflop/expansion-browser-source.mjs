// Emit the standalone browser benchmark with the exact production menu logic.
// No dependency on a local module loader in the page or an exposed app global.
import { readFileSync } from 'node:fs';
import ts from 'typescript';

function compile(fileName) {
  const source = readFileSync(new URL(`../../lib/postflop/${fileName}`, import.meta.url), 'utf8');
  return ts.transpileModule(source, {
    fileName,
    compilerOptions: { target: ts.ScriptTarget.ES2022, module: ts.ModuleKind.CommonJS },
  }).outputText;
}

const adaptiveSizing = compile('adaptive-sizing.ts');
const expansion = compile('expansion.ts');
const { fixtures } = JSON.parse(readFileSync(new URL('../../data/postflop/dcfr-wide-2026-12-19.json', import.meta.url)));
const deep = fixtures[64];
const flop32 = { ...deep, ranges: deep.ranges.map(range => range.slice(0, 32)) };
const wideFlops = [64, 128].map(width => ({ id: `flop-100bb-${width}`, game: fixtures[width] }));

process.stdout.write(`(() => {
  const sizing = (() => {
    const exports = {};
    ${adaptiveSizing}
    return exports;
  })();
  function require(name) {
    if (name === './adaptive-sizing') return sizing;
    throw new Error('Unknown benchmark module ' + name);
  }
  const exports = {};
  ${expansion}
  globalThis.postflopExpansionHelpers = exports;
  globalThis.postflopExpansionDeepFlop = ${JSON.stringify(flop32)};
  globalThis.postflopRefinementWideFlops = ${JSON.stringify(wideFlops)};
})();
`);
process.stdout.write(readFileSync(new URL('./expansion-benchmark.js', import.meta.url)));
