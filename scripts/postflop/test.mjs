import { run } from './build.mjs';
run('cargo', ['test', '--release', '--locked', '--manifest-path', 'postflop-core/Cargo.toml', '--features', 'allocation-tracking']);
run('cargo', ['test', '--release', '--locked', '--manifest-path', 'postflop-core/Cargo.toml', '--features', 'allocation-tracking,parallel']);
// Cargo skips the independent pairwise best-response oracle in example targets by default.
run('cargo', ['test', '--release', '--locked', '--manifest-path', 'postflop-core/Cargo.toml', '--features', 'allocation-tracking', '--example', 'betting_menu_audit']);
// Layout regressions intentionally exercise >1GB exact games. Keep these
// opt-in audits serial on the reference Mac instead of multiplying their heaps.
run(process.execPath, ['node_modules/vitest/vitest.mjs', 'run', 'lib/postflop', '--maxWorkers=1'], {
  // cargo test can build the native audit executable with parallel enabled.
  // Match the portable WASM's serial layout here, including its memory bound;
  // the Rust lane test above independently compares all three execution modes.
  env: { ...process.env, POSTFLOP_CORE_PARITY: '1', RAYON_NUM_THREADS: '1' },
});
