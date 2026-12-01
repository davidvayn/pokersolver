import { run } from './build.mjs';
run('cargo', ['test', '--release', '--locked', '--manifest-path', 'postflop-core/Cargo.toml', '--features', 'allocation-tracking']);
run(process.execPath, ['node_modules/vitest/vitest.mjs', 'run', 'lib/postflop'], {
  env: { ...process.env, POSTFLOP_CORE_PARITY: '1' },
});
