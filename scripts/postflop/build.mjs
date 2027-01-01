import { spawnSync } from 'node:child_process';
import { copyFileSync, existsSync, mkdirSync, readFileSync, readdirSync, writeFileSync } from 'node:fs';
import { createHash } from 'node:crypto';
import { homedir } from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const root = fileURLToPath(new URL('../../', import.meta.url));
const env = { ...process.env, PATH: `${path.join(homedir(), '.cargo', 'bin')}${path.delimiter}${process.env.PATH ?? ''}` };
export function run(command, args, options = {}) {
  const result = spawnSync(command, args, { cwd: root, env, stdio: 'inherit', ...options });
  if (result.error) throw result.error;
  if (result.status !== 0) throw new Error(`${command} failed (${result.status ?? result.signal})`);
}
run('cargo', ['build', '--release', '--locked', '--manifest-path', 'postflop-core/Cargo.toml', '--features', 'allocation-tracking']);
run('wasm-pack', ['build', 'postflop-core', '--release', '--target', 'web', '--out-dir', 'pkg', '--', '--locked', '--features', 'wasm,allocation-tracking']);
const destination = path.join(root, 'lib', 'postflop', 'pkg');
mkdirSync(destination, { recursive: true });
const outputs = ['postflop_core.js', 'postflop_core.d.ts', 'postflop_core_bg.wasm', 'postflop_core_bg.wasm.d.ts'];
for (const name of outputs) {
  const source = path.join(root, 'postflop-core', 'pkg', name);
  const target = path.join(destination, name);
  if (!existsSync(target) || !readFileSync(source).equals(readFileSync(target))) copyFileSync(source, target);
}
const digest = (file) => createHash('sha256').update(readFileSync(path.join(root, file))).digest('hex');
function rustSources(dir) {
  return readdirSync(path.join(root, dir), { withFileTypes: true }).flatMap((entry) => {
    const name = `${dir}/${entry.name}`;
    return entry.isDirectory() ? rustSources(name) : (name.endsWith('.rs') || name.endsWith('.bin')) ? [name] : [];
  });
}
const sourcePaths = [...rustSources('postflop-core/src'), 'postflop-core/Cargo.toml', 'postflop-core/Cargo.lock', 'scripts/postflop/build.mjs'].sort();
const version = (command) => {
  const result = spawnSync(command, ['--version'], { cwd: root, env, encoding: 'utf8' });
  if (result.status !== 0) throw new Error(`Cannot identify ${command}`);
  return result.stdout.trim();
};
const manifest = {
  schema: 'postflop-core-build-v1', target: 'web', features: ['wasm', 'allocation-tracking'],
  rustc: version('rustc'), wasmPack: version('wasm-pack'),
  sources: sourcePaths.map((file) => ({ path: file, sha256: digest(file) })),
  outputs: outputs.map((name) => ({ path: `lib/postflop/pkg/${name}`, sha256: digest(`lib/postflop/pkg/${name}`) })),
};
// Generated provenance has no timestamp or host path, so identical builds compare.
const manifestPath = path.join(destination, 'manifest.json');
const manifestText = `${JSON.stringify(manifest, null, 2)}\n`;
if (!existsSync(manifestPath) || readFileSync(manifestPath, 'utf8') !== manifestText) writeFileSync(manifestPath, manifestText);
