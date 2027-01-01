import { createHash } from 'node:crypto';
import { readFileSync, readdirSync } from 'node:fs';
import path from 'node:path';
import { describe, expect, it } from 'vitest';
import manifest from './pkg/manifest.json';
import threaded from './pkg-threaded/manifest.json';

describe('portable core generated-artifact identity', () => {
  it('pins every Rust source and committed binding/WASM byte', () => {
    function sources(dir: string): string[] {
      return readdirSync(dir, { withFileTypes: true }).flatMap((entry) => {
        const file = `${dir}/${entry.name}`;
        return entry.isDirectory() ? sources(file) : (file.endsWith('.rs') || file.endsWith('.bin')) ? [file] : [];
      });
    }
    expect(manifest.schema).toBe('postflop-core-build-v1');
    expect(manifest.sources.map((s) => s.path).sort()).toEqual([
      ...sources('postflop-core/src'), 'postflop-core/Cargo.toml', 'postflop-core/Cargo.lock', 'scripts/postflop/build.mjs',
    ].sort());
    for (const file of [...manifest.sources, ...manifest.outputs]) {
      expect(createHash('sha256').update(readFileSync(path.resolve(file.path))).digest('hex'), file.path).toBe(file.sha256);
    }
    expect(manifest.outputs).toHaveLength(4);
  });
  it('pins the parallel backend to the same math sources, generated helper and license notices', () => {
    expect(threaded.schema).toBe(manifest.schema);
    expect(threaded.sources.map(s => s.path).sort()).toEqual([
      ...manifest.sources.map(s => s.path), 'scripts/postflop/build-threaded.mjs',
    ].sort());
    for (const source of manifest.sources) expect(threaded.sources.find(s => s.path === source.path)).toEqual(source);
    for (const file of [...threaded.sources, ...threaded.outputs]) {
      expect(createHash('sha256').update(readFileSync(path.resolve(file.path))).digest('hex'), file.path).toBe(file.sha256);
    }
    expect(threaded.features).toEqual(['wasm', 'allocation-tracking', 'parallel', 'wasm-threads']);
    expect(threaded.maximumMemoryBytes).toBe(4_294_967_296);
    expect(threaded.outputs).toHaveLength(7);
    expect(threaded.outputs.some(f => /\/snippets\/wasm-bindgen-rayon-[^/]+\/src\/workerHelpers\.js$/.test(f.path))).toBe(true);
    expect(threaded.outputs.some(f => f.path === 'public/licenses/postflop-core.txt')).toBe(true);
    const pkg = JSON.parse(readFileSync('lib/postflop/pkg-threaded/package.json', 'utf8'));
    expect(pkg.main).toBe('postflop_core.js');
    expect(pkg.sideEffects).toContain('./snippets/*');
  });
});
