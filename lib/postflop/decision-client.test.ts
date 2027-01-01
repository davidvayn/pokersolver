import { describe, expect, it, vi } from 'vitest';
import { DecisionCheckClient } from './decision-client';
import type { DecisionCheckInput, DecisionCheckUpdate } from './decision-client';
import { decisionReplayLimits, prepareDecisionReplay, replayDecision } from './decision-worker-core';
import type { DecisionReplayRequest } from './decision-worker-core';
import { RiverSession } from './pkg/postflop_core.js';
import { testGame, testOptions, testSnapshot, testView } from './test-support';

function makePort() {
  return {
    onmessage: null as ((event: MessageEvent) => void) | null,
    onerror: null,
    onmessageerror: null,
    postMessage: vi.fn<(request: DecisionReplayRequest) => void>(),
    terminate: vi.fn(),
  };
}

function setup(game = testGame(), algorithm?: string) {
  const baselineView = testView(game);
  const snapshot = testSnapshot(game);
  if (algorithm) snapshot.algorithm = algorithm;
  const input: DecisionCheckInput = { game, snapshot, options: testOptions, retainedMemoryBytes: 65536,
    path: [], actor: 0, comboKey: game.ranges[0][0].comboKey, baselineView };
  const ports: ReturnType<typeof makePort>[] = [];
  const events: DecisionCheckUpdate[] = [];
  const client = new DecisionCheckClient(() => {
    const port = makePort();
    ports.push(port);
    return port;
  });
  const start = (value = input) => client.start(value, event => events.push(event));
  const send = (body: object, port = ports.at(-1)!) => port.onmessage?.({
    data: { schemaVersion: 1, jobId: port.postMessage.mock.calls[0][0].jobId, gameKey: snapshot.gameKey,
      strategyKey: snapshot.strategyKey, ...body },
  } as MessageEvent);
  const { interval, maximumIterations } = decisionReplayLimits(input);
  const observations = [
    { snapshot, view: baselineView },
    ...[1, 2].map(index => {
      const strategyKey = `${index}`.repeat(64);
      return { snapshot: { ...snapshot, strategyKey, iterations: snapshot.iterations + index * interval },
        view: { ...baselineView, strategyKey } };
    }),
  ];
  return { client, input, start, send, events, ports, observations, maximumIterations };
}

function wideFlopInput(input: DecisionCheckInput, algorithm = 'exact-flop-turn-river-weighted-dcfr-selective-v1'): DecisionCheckInput {
  const game = testGame([0, 5, 10]);
  game.ranges[1] = Array.from({ length: 512 }, (_, comboKey) => ({ comboKey, weight: 1 }));
  const options = { ...input.options, memoryBudgetBytes: 2 * 1024 ** 3 };
  const snapshot = { ...testSnapshot(game, options), algorithm, estimatedPeakBytes: 1_500_000_000 };
  return { ...input, game, options, snapshot, retainedMemoryBytes: 1_400_000_000, baselineView: undefined, computeThreads: 10 };
}

describe('decision check transport', () => {
  it.each([
    ['river', [0, 5, 10, 23, 28], undefined],
    ['learned flop', [0, 5, 10], 'exact-flop-turn-river-weighted-dcfr-learned-v1'],
    ['conditioned flop', [0, 5, 10], 'exact-flop-turn-river-weighted-dcfr-conditioned-v1'],
  ] as const)('pins %s progress and observations to the original request and releases the completed worker', (_label, board, algorithm) => {
    const f = setup(testGame([...board]), algorithm);
    f.start();
    const [port] = f.ports;
    expect(port.postMessage.mock.calls[0][0].input).not.toHaveProperty('baselineView');
    f.send({ jobId: Number.MAX_SAFE_INTEGER, kind: 'progress', iterations: 0, maximumIterations: f.maximumIterations });
    f.send({ kind: 'progress', iterations: 16, maximumIterations: f.maximumIterations });
    f.send({ kind: 'complete', observations: f.observations });
    expect(f.events.map(event => event.kind)).toEqual(['starting', 'progress', 'complete']);
    expect(f.events.at(-1)).toMatchObject({ kind: 'complete', result: { status: 'within-tolerance' } });
    expect(port.terminate).toHaveBeenCalledOnce();
  });

  it('drops late replies after replacement and cancellation', () => {
    const f = setup();
    f.start();
    f.start();
    f.send({ kind: 'complete', observations: f.observations }, f.ports[0]);
    f.client.cancel();
    f.send({ kind: 'complete', observations: f.observations });
    expect(f.events.map(event => event.kind)).toEqual(['starting', 'cancelled', 'starting', 'cancelled']);
    for (const port of f.ports) expect(port.terminate).toHaveBeenCalledOnce();
  });

  it.each([
    ['cycle', 'selective'],
    ['active', 'cycle'],
    ['learned', 'active'],
    ['conditioned', 'learned'],
  ])('rejects a %s replay with a %s observation even when strategy and game keys match', (schedule, previous) => {
    const f = setup(testGame([0, 5, 10]), `exact-flop-turn-river-weighted-dcfr-${schedule}-v1`);
    f.start();
    const [first, second, third] = f.observations;
    const legacy = { ...second, snapshot: { ...second.snapshot, algorithm: `exact-flop-turn-river-weighted-dcfr-${previous}-v1` } };
    f.send({ kind: 'complete', observations: [first, legacy, third] });
    expect(f.events.at(-1)).toMatchObject({ kind: 'unavailable', reason: expect.stringContaining('observation identity') });
    expect(f.ports[0].terminate).toHaveBeenCalledOnce();
  });

  it.each(['learned', 'conditioned'])('rejects %s replay when the original checkpoint has a different strategy key', schedule => {
    const f = setup(testGame([0, 5, 10]), `exact-flop-turn-river-weighted-dcfr-${schedule}-v1`);
    f.start();
    const [first, ...later] = f.observations;
    const strategyKey = 'c'.repeat(64);
    f.send({ kind: 'complete', observations: [
      { snapshot: { ...first.snapshot, strategyKey }, view: { ...first.view, strategyKey } }, ...later,
    ] });
    expect(f.events.at(-1)).toMatchObject({ kind: 'unavailable', reason: expect.stringContaining('snapshot identity') });
    expect(f.ports[0].terminate).toHaveBeenCalledOnce();
  });

  it('releases the worker after a malformed result or expiry', () => {
    vi.useFakeTimers();
    try {
      const f = setup();
      f.start({ ...f.input, baselineView: undefined });
      f.send({ kind: 'complete', observations: f.observations.slice(1) });
      expect(f.events.at(-1)).toMatchObject({ kind: 'unavailable', reason: expect.stringContaining('snapshot identity') });
      f.start();
      vi.advanceTimersByTime(30_000);
      expect(f.events.at(-1)).toMatchObject({ kind: 'unavailable', reason: expect.stringContaining('30-second') });
      for (const port of f.ports) expect(port.terminate).toHaveBeenCalledOnce();
    } finally {
      vi.useRealTimers();
    }
  });

  it('gives the explicitly approved wide flop replay five minutes and releases it on cancel or expiry', () => {
    vi.useFakeTimers();
    try {
      const f = setup();
      const input = { ...wideFlopInput(f.input), allowExtendedMemory: true as const };
      f.start(input);
      expect(f.ports[0].postMessage.mock.calls[0][0].input).toMatchObject({
        allowExtendedMemory: true, options: { memoryBudgetBytes: 2 * 1024 ** 3 },
      });
      vi.advanceTimersByTime(30_000);
      expect(f.events.at(-1)).toEqual({ kind: 'starting' });
      f.client.cancel();
      expect(f.ports[0].terminate).toHaveBeenCalledOnce();
      f.start(input);
      vi.advanceTimersByTime(300_000);
      expect(f.events.at(-1)).toMatchObject({ kind: 'unavailable', reason: expect.stringContaining('5-minute') });
      expect(f.ports[1].terminate).toHaveBeenCalledOnce();
    } finally {
      vi.useRealTimers();
    }
  });

  it.each([
    ['wide-flop-selective', 'exact-flop-turn-river-weighted-dcfr-selective-v1'],
    ['wide-flop-cycle', 'exact-flop-turn-river-weighted-dcfr-cycle-v1'],
    ['wide-flop-active', 'exact-flop-turn-river-weighted-dcfr-active-v1'],
    ['wide-flop-learned', 'exact-flop-turn-river-weighted-dcfr-learned-v1'],
    ['wide-flop-conditioned', 'exact-flop-turn-river-weighted-dcfr-conditioned-v1'],
  ])('preflights %s replay with the approved cap and original quality target', (trainingSchedule, algorithm) => {
    const input = wideFlopInput(setup().input, algorithm);
    const planner = { postflop_solver_plan: vi.fn((request: string, _lanes: number) => {
      const { options } = JSON.parse(request);
      const estimatedPeakBytes = input.snapshot.estimatedPeakBytes;
      return JSON.stringify({ ok: true, result: {
        schemaVersion: 1, gameKey: input.snapshot.gameKey, memoryBudgetBytes: options.memoryBudgetBytes,
        estimatedPeakBytes, fits: estimatedPeakBytes <= options.memoryBudgetBytes, workerThreads: 10,
        comboActionCellsUpperBound: 20_000_000, publicNodesUpperBound: 10_000, maximumPrivateRows: 512,
      } });
    }) };
    expect(() => prepareDecisionReplay(input, planner)).toThrow('insufficient memory');
    const approved = { ...input, allowExtendedMemory: true as const };
    const result = prepareDecisionReplay(approved, planner);
    expect(JSON.parse(result.encoded)).toEqual({ game: input.game, trainingSchedule,
      options: { memoryBudgetBytes: 2_600_000_000, targetPotFraction: input.options.targetPotFraction } });
    expect(result.lanes).toBe(10);
    expect(planner.postflop_solver_plan).toHaveBeenLastCalledWith(result.encoded, 10);
    expect(() => prepareDecisionReplay({ ...approved, computeThreads: 8 }, planner))
      .toThrow('Invalid solving-layout preflight');
    const engine = { RiverSession, postflop_reset_allocation_peak: vi.fn(),
      postflop_allocation_stats: () => JSON.stringify({ enabled: true, peakBytes: 2_600_000_001 }) };
    expect(() => replayDecision(approved, result, engine, new WebAssembly.Memory({ initial: 1 }), vi.fn()))
      .toThrow('reached its working memory limit');
    expect(() => prepareDecisionReplay({ ...approved, retainedMemoryBytes: 2_500_000_001 }, planner))
      .toThrow('insufficient memory');
    expect(() => decisionReplayLimits({ ...setup().input, allowExtendedMemory: true })).toThrow('extended memory approval');
  });
});
