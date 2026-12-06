import { existsSync, readFileSync, readdirSync } from 'node:fs';
import { dirname, join, resolve } from 'node:path';
import ts from 'typescript';
import { describe, expect, it } from 'vitest';

const root = process.cwd();
// Exact files, not directories: ignored historical build caches may still exist.
const retired = [
  'lib/solver/client.ts', 'lib/solver/worker.ts', 'lib/solver/tree.ts',
  'components/solver/SolverWorkspace.tsx', 'components/solver/SolverLineNavigator.tsx',
  'components/range/RangeEditor.tsx',
  'wasm/Cargo.toml', 'wasm/src/lib.rs', 'wasm/src/eval.rs',
  'lib/solver/pkg/poker_solver_wasm.js', 'lib/solver/pkg/poker_solver_wasm_bg.wasm',
  'public/wasm/poker_solver_wasm_bg.wasm',
];
const withoutExtension = (path: string) => path.replace(/\.(?:[cm]?[jt]sx?)$/, '');
const retiredModules = retired.map(path => withoutExtension(resolve(root, path)));

function retiredReferences(filename: string, text: string): string[] {
  const source = ts.createSourceFile(filename, text, ts.ScriptTarget.Latest, true);
  const found: string[] = [];
  function visit(node: ts.Node) {
    // Includes static/dynamic imports, re-exports, require() and worker URLs.
    if (ts.isStringLiteralLike(node)) {
      const value = node.text;
      const candidate = withoutExtension(value.startsWith('@/')
        ? resolve(root, value.slice(2)) : resolve(dirname(filename), value));
      if (value.includes('poker_solver_wasm') || retiredModules.includes(candidate)) found.push(value);
    }
    ts.forEachChild(node, visit);
  }
  visit(source);
  return found;
}

function sourceFiles(directory: string): string[] {
  return readdirSync(directory, { withFileTypes: true }).flatMap(entry => {
    const path = join(directory, entry.name);
    if (entry.isDirectory()) return entry.name === 'pkg' ? [] : sourceFiles(path);
    return /\.(?:[cm]?[jt]sx?)$/.test(path) && !/\.test\./.test(path) ? [path] : [];
  });
}

describe('M7 solver implementation boundary', () => {
  it('retires the uncalled one-street implementation and its deployable assets', () => {
    expect(retired.filter(path => existsSync(resolve(root, path)))).toEqual([]);
  });

  it('keeps all live source independent of the retired worker, tree and workspace', () => {
    const files = ['app', 'components', 'lib', 'scripts'].flatMap(path => sourceFiles(resolve(root, path)));
    files.push(resolve(root, 'next.config.js'));
    const violations = files.flatMap(path => retiredReferences(path, readFileSync(path, 'utf8'))
      .map(reference => ({ path, reference })));
    expect(violations).toEqual([]);
  });

  it('detects alias imports, relative imports, worker URLs and the retired public asset', () => {
    const path = resolve(root, 'lib/solver/example.ts');
    expect(retiredReferences(path, `
      import type { NodeStrategy } from '@/lib/solver/client';
      export { useSolver } from './client';
      new Worker(new URL('./worker.ts', import.meta.url));
      fetch('/wasm/poker_solver_wasm_bg.wasm');
    `)).toHaveLength(4);
    expect(retiredReferences(path, `import type { NodeStrategy } from './strategy';`)).toEqual([]);
  });

  it('shares only pure display types, without React, worker or engine coupling', () => {
    const path = resolve(root, 'lib/solver/strategy.ts');
    const source = ts.createSourceFile(path, readFileSync(path, 'utf8'), ts.ScriptTarget.Latest, true);
    expect(source.statements.length).toBeGreaterThan(0);
    expect(source.statements.every(statement => ts.isInterfaceDeclaration(statement))).toBe(true);
  });
});
