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
  const { buildLearnedTeachers } = await server.ssrLoadModule('/scripts/postflop/learned-teachers-input.ts');
  process.stdout.write(`${JSON.stringify(buildLearnedTeachers(process.argv.slice(2)))}\n`);
} finally {
  await server.close();
}
