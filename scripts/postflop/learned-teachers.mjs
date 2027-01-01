/** Emit full-range teacher requests for the native fitter on stdout. */
import { fileURLToPath } from 'node:url';
import { createServer } from 'vite';

const root = fileURLToPath(new URL('../..', import.meta.url));
const server = await createServer({
  root,
  configFile: false,
  logLevel: 'silent',
  resolve: { alias: { '@': root } },
  server: { middlewareMode: true, watch: null, ws: false },
});
try {
  const { buildLearnedTeachers, buildConditionedTeachers } = await server.ssrLoadModule('/scripts/postflop/learned-teachers-input.ts');
  const args = process.argv.slice(2);
  const teachers = args.length === 1 && args[0] === '--conditioned'
    ? buildConditionedTeachers() : buildLearnedTeachers(args);
  process.stdout.write(`${JSON.stringify(teachers)}\n`);
} finally {
  await server.close();
}
