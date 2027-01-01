import { describe, expect, it, vi } from 'vitest';
import { DecisionCheckClient } from './decision-client';
import type { DecisionCheckInput, DecisionCheckUpdate } from './decision-client';
import { decisionReplayLimits } from './decision-worker-core';
import type { DecisionReplayRequest } from './decision-worker-core';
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

function setup() {
  const game = testGame();
  const baselineView = testView(game);
  const snapshot = testSnapshot(game);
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

describe('decision check transport', () => {
  it('pins progress and observations to the original request and releases the completed worker', () => {
    const f = setup();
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
});
