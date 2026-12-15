import assert from 'node:assert/strict';
import { test } from 'node:test';
import { cleanup, plan } from './retention.mjs';

const projectId = 'prj_7GqAHF0NAJBX9xeREAbuhtlXTMmO';
function release(n, changes = {}) {
  return {
    uid: 'dpl_' + n, projectId, ownerId: 'team_ZRX3SWMqbg6QQuv43ceQnXDo', name: 'pokersolver',
    createdAt: n, target: 'production', state: 'READY', readySubstate: 'PROMOTED',
    isRollbackCandidate: n === 3 || n === 4,
    meta: {
      githubCommitOrg: 'davidvayn', githubCommitRepo: 'pokersolver', githubRepoId: '1304420462',
      githubCommitRef: 'main', githubCommitSha: 'a'.repeat(40),
    }, ...changes,
  };
}

function sample() {
  return {
    deployments: [release(1), release(4), release(3), release(2)],
    aliases: ['pokersolver.vercel.app', 'pokersolver-git-main-vayntrub2006-4377s-projects.vercel.app']
      .map(alias => ({ projectId, alias, deploymentId: 'dpl_4' })),
  };
}

test('uses deployment IDs even for same-commit redeploys and defaults to dry run', () => {
  const state = sample();
  const expected = { live: 'dpl_4', rollback: 'dpl_3', remove: ['dpl_2', 'dpl_1'] };
  assert.deepEqual(cleanup({ read: () => state, remove: assert.fail }), expected);
  const api = {
    read: () => state,
    remove: id => { state.deployments = state.deployments.filter(d => d.uid !== id); },
  };
  assert.deepEqual(cleanup(api, true), expected);
  assert.deepEqual(state.deployments.map(d => d.uid), ['dpl_4', 'dpl_3']);
  assert.deepEqual(cleanup(api, true).remove, []);
});

test('skips previews, failed builds, in-flight builds, other projects, branches and aliases', () => {
  const state = sample();
  state.deployments.push(release(5, { target: null }), release(6, { state: 'ERROR' }), release(7, { state: 'BUILDING' }));
  state.aliases.push({ projectId, alias: 'custom.example', deploymentId: 'dpl_2' });
  for (const changes of [
    { ownerId: 'other' }, { projectId: 'other' }, { readySubstate: 'STAGED' },
    { meta: { ...release(1).meta, githubCommitRef: 'preview/test' } },
    { isRollbackCandidate: true }, { isRollbackCandidate: undefined }, { uid: 'pokersolver' },
  ]) {
    state.deployments[0] = release(1, changes);
    assert.deepEqual(plan(state).remove, []);
  }
});

test('requires both live aliases, a confirmed rollback and unambiguous ordering', () => {
  for (const mutate of [
    s => s.aliases.pop(),
    s => s.aliases.push({ ...s.aliases[0], deploymentId: 'dpl_1' }),
    s => { s.aliases[0].deploymentId = 'dpl_3'; },
    s => { s.deployments[2].isRollbackCandidate = false; },
    s => { s.deployments[1].createdAt = 3; },
    s => { s.deployments[0].createdAt = 3; },
    s => { s.deployments[1].meta.githubCommitRef = 'another'; },
    s => { s.deployments = [release(4)]; },
  ]) {
    const state = sample();
    mutate(state);
    assert.equal(cleanup({ read: () => state, remove: assert.fail }, true), null);
  }
});

test('stops if production or any candidate alias changes between reads', () => {
  for (const id of ['dpl_2', 'dpl_3']) {
    const state = sample();
    let reads = 0;
    assert.throws(() => cleanup({
      read() {
        if (++reads === 2) {
          if (id === 'dpl_2') state.aliases.push({ projectId, alias: 'protected', deploymentId: id });
          else state.aliases[1].deploymentId = id;
        }
        return state;
      },
      remove: assert.fail,
    }, true), /changed/);
  }
});

test('verifies removal and fails closed on incomplete reads', () => {
  assert.throws(() => cleanup({ read: sample, remove() {} }, true), /Could not verify/);
  assert.throws(() => cleanup({ read: () => ({}), remove: assert.fail }, true));
  const state = sample();
  state.deployments.push(release(1));
  assert.throws(() => plan(state), /Duplicate/);
});
