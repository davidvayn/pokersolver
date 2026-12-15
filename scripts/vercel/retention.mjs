// Only retire superseded, unaliased PokerSolver releases. Dry run by default.
import { execFileSync } from 'node:child_process';
import { pathToFileURL } from 'node:url';

const team = 'team_ZRX3SWMqbg6QQuv43ceQnXDo';
const project = 'prj_7GqAHF0NAJBX9xeREAbuhtlXTMmO';
const production = ['pokersolver.vercel.app', 'pokersolver-git-main-vayntrub2006-4377s-projects.vercel.app'];

function mainRelease(d) {
  return d.projectId === project && d.ownerId === team && d.name === 'pokersolver'
    && d.target === 'production' && d.state === 'READY' && d.readySubstate === 'PROMOTED'
    && d.meta?.githubRepoId === '1304420462' && d.meta.githubCommitRef === 'main'
    && d.meta.githubCommitOrg === 'davidvayn' && d.meta.githubCommitRepo === 'pokersolver'
    && /^[0-9a-f]{40}$/.test(d.meta.githubCommitSha)
    && /^dpl_[a-zA-Z0-9]+$/.test(d.uid) && Number.isSafeInteger(d.createdAt);
}

export function plan({ deployments, aliases }) {
  const ready = deployments.filter(d => d.target === 'production' && d.state === 'READY')
    .sort((a, b) => b.createdAt - a.createdAt);
  const [live, rollback, ...older] = ready;
  if (!live || !rollback) return null;
  if (new Set(ready.map(d => d.uid)).size !== ready.length) throw new Error('Duplicate deployment IDs');
  // A rollback, a promotion in progress, or a different source must never
  // be mistaken for a normal release by sorting on creation time alone.
  if (![live, rollback].every(d => mainRelease(d) && d.isRollbackCandidate === true)
    || live.createdAt <= rollback.createdAt
    || older.some(d => !Number.isSafeInteger(d.createdAt) || d.createdAt >= rollback.createdAt)) return null;
  for (const name of production) {
    const matches = aliases.filter(a => a.alias === name);
    if (matches.length !== 1 || matches[0].projectId !== project || matches[0].deploymentId !== live.uid) return null;
  }
  const protectedIds = new Set(aliases.map(a => a.deploymentId));
  const remove = older.filter(d => mainRelease(d) && d.isRollbackCandidate === false
    && !protectedIds.has(d.uid)).map(d => d.uid);
  return { live: live.uid, rollback: rollback.uid, remove };
}

export function cleanup({ read, remove }, apply = false) {
  const first = plan(read());
  if (!first || !apply || !first.remove.length) return first;
  for (const id of first.remove) {
    // Never extend the set during a run. Recheck before each single-ID delete.
    const next = plan(read());
    if (next?.live !== first.live || next.rollback !== first.rollback || !next.remove.includes(id)) {
      throw new Error('Deployment or alias changed. Stopping before deletion.');
    }
    remove(id);
  }
  const after = read();
  const verified = plan(after);
  if (verified?.live !== first.live || verified.rollback !== first.rollback
    || after.deployments.some(d => first.remove.includes(d.uid))) {
    throw new Error('Could not verify retained deployments after cleanup');
  }
  return first;
}

function cli(...args) {
  return execFileSync('vercel', [...args, '--scope', team], {
    encoding: 'utf8', timeout: 45_000, maxBuffer: 16 * 1024 * 1024,
    stdio: ['ignore', 'pipe', 'inherit'],
  });
}

function rows(endpoint, key, ...filters) {
  const result = JSON.parse(cli('api', endpoint, '-q', 'projectId=' + project, '-q', 'limit=100', ...filters));
  if (!Array.isArray(result[key]) || result.pagination?.next !== null
    || result.pagination.count !== result[key].length) {
    throw new Error('Incomplete ' + key + ' inventory. No deletion allowed.');
  }
  return result[key];
}

const vercel = {
  read() {
    return {
      deployments: rows('/v7/deployments', 'deployments', '-q', 'target=production', '-q', 'state=READY'),
      aliases: rows('/v4/aliases', 'aliases'),
    };
  },
  remove(id) {
    cli('remove', id, '--safe', '--confirm-name', id);
  },
};

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  const apply = process.argv[2] === '--apply';
  if (process.argv.length > 3 || (process.argv[2] && !apply)) throw new Error('Usage: retention.mjs [--apply]');
  const result = cleanup(vercel, apply);
  console.log(new Date().toISOString(), apply ? 'Applied' : 'Dry run', result ?? 'No confirmed production pair. Skipped.');
}
