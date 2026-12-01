import { createHash } from 'node:crypto';
import { readFileSync, readdirSync } from 'node:fs';
import path from 'node:path';
import { describe, expect, it } from 'vitest';
import manifest from './pkg/manifest.json';

describe('portable core generated-artifact identity', () => {
  it('pins every Rust source and committed binding/WASM byte', () => {
    function sources(dir: string): string[] {
      return readdirSync(dir, { withFileTypes: true }).flatMap((entry) => {
        const file = `${dir}/${entry.name}`;
        return entry.isDirectory() ? sources(file) : file.endsWith('.rs') ? [file] : [];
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
});
