import { createHash } from 'node:crypto';
import { spawnSync } from 'node:child_process';
import { readFileSync } from 'node:fs';
import path from 'node:path';
import { beforeAll, describe, expect, it } from 'vitest';
import reference from '@/data/postflop/reference-v1.json';
import benchmark from '@/data/postflop/benchmark-v1.json';
import * as wasm from './pkg/postflop_core.js';
import { benchmarkGame } from './fixtures';
import type { CoreRequest, CoreReply, PostflopGameSpec } from './types';

const enabled = process.env.POSTFLOP_CORE_PARITY === '1';
let instance: wasm.InitOutput;
function native(request: CoreRequest): CoreReply {
  const result = spawnSync(path.resolve('postflop-core/target/release/postflop-core'), ['--allocation-stats'], {
    input: JSON.stringify(request), encoding: 'utf8', maxBuffer: 8 * 1024 * 1024, timeout: 30_000,
  });
  if (result.error) throw result.error;
  expect(result.status, result.stderr).toBe(0);
  const stats = JSON.parse(result.stderr.trim());
  expect(stats.enabled).toBe(true);
  expect(stats.peakBytes).toBeGreaterThanOrEqual(stats.liveBytes);
  return JSON.parse(result.stdout) as CoreReply;
}
function compare(request: CoreRequest): CoreReply {
  const result = JSON.parse(wasm.postflop_request(JSON.stringify(request))) as CoreReply;
  expect(result).toEqual(native(request));
  if (result.ok) {
    expect(createHash('sha256').update(result.result.canonicalGameJson).digest('hex')).toBe(result.result.gameKey);
    expect(JSON.parse(result.result.canonicalGameJson)).toEqual(result.result.canonicalGame);
    expect(result.result.policyAvailable).toBe(false);
    expect(result.result.memory.allocationAuthorized).toBe(false);
  }
  return result;
}

describe.runIf(enabled)('actual portable native/WASM parity (not solver qualification)', () => {
  beforeAll(() => {
    instance = wasm.initSync({ module: readFileSync(path.resolve('lib/postflop/pkg/postflop_core_bg.wasm')) });
    wasm.postflop_reset_allocation_peak();
  });

  it.each(reference.fixtures)('replays $id with identical rules and root-incremental payoffs', (fixture) => {
    const reply = compare({ schemaVersion: 1, op: 'replay', game: fixture.game as PostflopGameSpec,
      events: fixture.events as CoreRequest['events'], showdown: fixture.showdown as CoreRequest['showdown'] });
    expect(reply.ok).toBe(true);
    if (!reply.ok) return;
    expect(reply.result.state.phase).toBe(fixture.expected.phase);
    expect(reply.result.settlement?.stacks).toEqual(fixture.expected.settledStacks);
    expect(reply.result.settlement?.netChips).toEqual(fixture.expected.netChips);
  });

  it.each(benchmark.cases)('preflights $id without training or allocating a policy tree', ({ id }) => {
    const reply = compare({ schemaVersion: 1, op: 'inspect', game: benchmarkGame(id) });
    expect(reply.ok).toBe(true);
    if (!reply.ok) return;
    expect(reply.result.actions.length).toBeGreaterThan(0);
    const source = benchmark.cases.find((c) => c.id === id)!;
    source.rangeProfiles.forEach((profile, p) => {
      if (profile === 'full') {
        const legal = 52 - source.board.length;
        expect(reply.result.canonicalGame.ranges[p]).toHaveLength(legal * (legal - 1) / 2);
      }
    });
  });

  it('fails identically on malformed games, stale/off-tree actions and unsupported rake', () => {
    for (const mutate of [
      (g: PostflopGameSpec) => { g.board[1] = g.board[0]; },
      (g: PostflopGameSpec) => { g.ranges[0][0].weight = -1; },
      (g: PostflopGameSpec) => { (g.payoff as {kind: string}).kind = 'raked'; },
    ]) {
      const game = benchmarkGame(benchmark.cases[0].id); mutate(game);
      expect(compare({ schemaVersion: 1, op: 'inspect', game }).ok).toBe(false);
    }
    expect(compare({ schemaVersion: 1, op: 'replay', game: benchmarkGame(benchmark.cases[0].id),
      events: [{ kind: 'action', id: 'wager:999999999' }] }).ok).toBe(false);
  });

  it('reports bounded actual allocations separately from projected tree memory', () => {
    const stats = JSON.parse(wasm.postflop_allocation_stats());
    expect(stats.enabled).toBe(true);
    expect(stats.peakBytes).toBeGreaterThan(0);
    expect(stats.peakBytes).toBeLessThan(32 * 1024 * 1024);
    expect(instance.memory.buffer.byteLength).toBeLessThan(64 * 1024 * 1024);
    // Neither allocator requests nor linear memory assert whole-browser RSS.
  });
});
