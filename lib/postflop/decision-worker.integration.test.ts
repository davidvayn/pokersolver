import { readFileSync } from 'node:fs';
import { beforeAll, describe, expect, it, vi } from 'vitest';
import { assessDecisionCheck } from './decision-check';
import { decisionReplayLimits, prepareDecisionReplay, replayDecision } from './decision-worker-core';
import type { DecisionReplayInput } from './decision-worker-core';
import * as wasm from './pkg/postflop_core.js';
import { testGame, testOptions } from './test-support';
import type { RiverSnapshot, RiverView } from './types';

let memory: WebAssembly.Memory;
beforeAll(() => {
  memory = wasm.initSync({ module: readFileSync('lib/postflop/pkg/postflop_core_bg.wasm') }).memory;
});

function freeze(board: number[], path: string[], actor: 0 | 1) {
  const game = testGame(board);
  game.betting.streets[2].bets[actor].push({ kind: 'to', chips: 1000 });
  const options = { ...testOptions };
  const session = new wasm.RiverSession(JSON.stringify({ game, options }));
  try {
    for (let i = 0; i < 64; i++) session.step(1);
    const snapshot: RiverSnapshot = JSON.parse(session.checkpoint());
    expect(snapshot.quality.qualified).toBe(true);
    session.finish_training();
    const view: RiverView = JSON.parse(session.view(snapshot.strategyKey, JSON.stringify(path)));
    const input: DecisionReplayInput = { game, options, snapshot, path, actor, comboKey: game.ranges[actor][0].comboKey,
      retainedMemoryBytes: memory.buffer.byteLength, computeThreads: 1 };
    return { input, view };
  } finally {
    session.free();
  }
}

describe('same-game decision replay against the portable WASM engine', () => {
  it.each([
    { board: [0, 5, 10, 23, 28], path: [], actor: 0 as const },
    { board: [0, 5, 10, 23], path: ['check', 'check', 'card:28', 'check'], actor: 1 as const },
  ])('reproduces the original qualified row and certifies later policies for $path', ({ board, path, actor }) => {
    const { input, view } = freeze(board, path, actor);
    const progress = vi.fn();
    const observations = replayDecision(input, prepareDecisionReplay(input, wasm), wasm, memory, progress);
    expect(progress).toHaveBeenCalledWith(0, decisionReplayLimits(input).maximumIterations);
    expect(observations).toHaveLength(3);
    expect(observations[0]).toEqual({ snapshot: input.snapshot, view });
    expect(observations.map(o => o.snapshot.iterations)).toEqual([64, 80, 96]);
    expect(observations.every(o => o.snapshot.quality.qualified && o.view.state.toAct === actor)).toBe(true);
    expect(assessDecisionCheck({ path, actor, comboKey: input.comboKey }, observations).status).toBe('within-tolerance');
  });

  it('fails closed on the wrong frozen fingerprint, wrong game, or combined memory budget', () => {
    const { input } = freeze([0, 5, 10, 23, 28], [], 0);
    const wrongStrategy = { ...input, snapshot: { ...input.snapshot, strategyKey: 'a'.repeat(64) } };
    expect(() => replayDecision(wrongStrategy, prepareDecisionReplay(wrongStrategy, wasm), wasm, memory, vi.fn()))
      .toThrow('snapshot identity');

    const wrongGame = structuredClone(input);
    wrongGame.game.stacks[0]++;
    expect(() => prepareDecisionReplay(wrongGame, wasm)).toThrow('changed the game or budget');

    const lowMemory = { ...input, retainedMemoryBytes: input.options.memoryBudgetBytes - 32 * 1024 * 1024 };
    expect(() => prepareDecisionReplay(lowMemory, wasm)).toThrow('insufficient memory');
  });
});
