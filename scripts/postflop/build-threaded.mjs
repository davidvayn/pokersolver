// Builds the ordinary portable package first; production npm builds consume
// committed packages and do not require a nightly compiler on deployment hosts.
import { run } from './build.mjs';
import { spawnSync } from 'node:child_process';
import { copyFileSync, existsSync, mkdirSync, readFileSync, readdirSync, writeFileSync } from 'node:fs';
import { createHash } from 'node:crypto';
import { homedir } from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const root = fileURLToPath(new URL('../../', import.meta.url));
const nightly = 'nightly-2025-11-15'; // Version tested by upstream wasm-bindgen-rayon.
const flags = [
  '-C target-feature=+atomics,+bulk-memory,+simd128', '-C link-arg=--shared-memory',
  '-C link-arg=--max-memory=4294967296', '-C link-arg=--import-memory',
  ...['__wasm_init_tls','__tls_size','__tls_align','__tls_base'].map(name => `-C link-arg=--export=${name}`),
].join(' ');
const env = { ...process.env, PATH: `${path.join(homedir(), '.cargo', 'bin')}${path.delimiter}${process.env.PATH ?? ''}` };
run('rustup', ['run', nightly, 'wasm-pack', 'build', 'postflop-core', '--release', '--target', 'web',
  '--out-dir', 'pkg-threaded', '--', '--locked', '--features', 'wasm-threads,allocation-tracking', '-Z', 'build-std=std,panic_abort'], {
  env: { ...env, RUSTFLAGS: flags, CARGO_TARGET_DIR: path.join(root, 'postflop-core/target/threaded') },
});

function files(directory) {
  return readdirSync(path.join(root, directory), { withFileTypes: true }).flatMap(entry => {
    const relative = `${directory}/${entry.name}`;
    return entry.isDirectory() ? files(relative) : [relative];
  });
}
function writeIfChanged(relative, contents) {
  const file = path.join(root, relative); mkdirSync(path.dirname(file), { recursive: true });
  if (!existsSync(file) || readFileSync(file, 'utf8') !== contents) writeFileSync(file, contents);
}
// Keep generated text diff-clean without modifying upstream code/notices or
// binary bytes. Some published helpers and license files use CRLF endings.
const normalizeText = contents => contents.replace(/\r\n?/g, '\n').replace(/[ \t]+$/gm, '');
const destination = 'lib/postflop/pkg-threaded';
const outputs = files('postflop-core/pkg-threaded').filter(file => /\.(js|d\.ts|wasm)$/.test(file) || file.endsWith('/package.json')).map(source => {
  const target = `${destination}/${source.slice('postflop-core/pkg-threaded/'.length)}`;
  mkdirSync(path.dirname(path.join(root, target)), { recursive: true });
  if (!source.endsWith('.wasm')) writeIfChanged(target, normalizeText(readFileSync(path.join(root,source),'utf8')));
  else if (!existsSync(path.join(root,target)) || !readFileSync(path.join(root,source)).equals(readFileSync(path.join(root,target)))) {
    copyFileSync(path.join(root,source), path.join(root,target));
  }
  return target;
});

// Preserve upstream license/notice text, including dual-license and Unicode
// notices. Package metadata/URLs contain no machine paths in the public output.
const metadata = spawnSync('cargo', ['metadata', '--locked', '--format-version', '1', '--manifest-path', 'postflop-core/Cargo.toml', '--features', 'wasm-threads,allocation-tracking'], { cwd: root, env, encoding: 'utf8', maxBuffer: 8*1024*1024 });
if (metadata.status !== 0) throw new Error(metadata.stderr);
let notices = 'Postflop core dependency notices\n\nThe application remains MIT-licensed. Dependencies retain their own licenses.\n';
const packages = JSON.parse(metadata.stdout).packages;
for (const pkg of packages.filter(pkg => pkg.source).sort((a,b)=>a.name.localeCompare(b.name))) {
  const directory = path.dirname(pkg.manifest_path);
  const licenses = readdirSync(directory, { withFileTypes: true }).filter(entry => entry.isFile() && /^(LICENSE|COPYING|COPYRIGHT|NOTICE)(?:[-_.].*)?$/i.test(entry.name)).map(entry=>entry.name).sort();
  if (!pkg.license) throw new Error(`Review missing license declaration for ${pkg.name}`);
  notices += `\n\n${'='.repeat(72)}\n${pkg.name} ${pkg.version}\nSPDX: ${pkg.license}\n${pkg.repository ?? ''}\n`;
  if (!licenses.length) {
    // This published version declares a dual license but ships no license file
    // (also absent in its pinned upstream tree). Select its Apache alternative,
    // reproduce the standard text and retain the upstream README/declaration.
    const vcs = JSON.parse(readFileSync(path.join(directory,'.cargo_vcs_info.json'),'utf8'));
    if (pkg.name !== 'wasm_sync' || pkg.version !== '0.1.2' || pkg.license !== 'MIT OR Apache-2.0'
      || vcs.git.sha1 !== 'cc027b3b27c2e24e3cd5c7a6cc63306eff724af5') throw new Error(`Review missing license text for ${pkg.name}`);
    const rayon = packages.find(p => p.name === 'rayon-core' && p.source);
    notices += `\nApache-2.0 alternative selected. Upstream commit: ${vcs.git.sha1}\n`;
    notices += `\n--- Upstream README ---\n${readFileSync(path.join(directory,'README.md'),'utf8')}\n`;
    notices += `\n--- Apache-2.0 license text ---\n${readFileSync(path.join(path.dirname(rayon.manifest_path),'LICENSE-APACHE'),'utf8')}\n`;
  }
  for (const file of licenses) notices += `\n--- ${file} ---\n${readFileSync(path.join(directory,file),'utf8')}\n`;
}
const noticeFile = 'public/licenses/postflop-core.txt';
writeIfChanged(noticeFile, `${normalizeText(notices).trimEnd()}\n`); outputs.push(noticeFile);
const digest = file => createHash('sha256').update(readFileSync(path.join(root,file))).digest('hex');
const scalar = JSON.parse(readFileSync(path.join(root,'lib/postflop/pkg/manifest.json'),'utf8'));
const version = spawnSync('rustup',['run',nightly,'rustc','--version'],{cwd:root,env,encoding:'utf8'});
if(version.status!==0)throw new Error(version.stderr);
const manifest = {
  schema:'postflop-core-build-v1',target:'web',features:['wasm','allocation-tracking','parallel','wasm-threads'],
  rustc:version.stdout.trim(),wasmPack:scalar.wasmPack,nightly,rustflags:flags,maximumMemoryBytes:4_294_967_296,
  sources:[...scalar.sources,{path:'scripts/postflop/build-threaded.mjs',sha256:digest('scripts/postflop/build-threaded.mjs')}],
  outputs:outputs.sort().map(file=>({path:file,sha256:digest(file)})),
};
writeIfChanged(`${destination}/manifest.json`,`${JSON.stringify(manifest,null,2)}\n`);
