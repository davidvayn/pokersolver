import { afterEach, describe, expect, it, vi } from 'vitest';
import { RiverClient, type RiverUpdate } from './client';
import type { LiveCommand, LiveFrame } from './live-types';
import { validateLiveFrame } from './live-validation';
import { testGame, testKey, testOptions, testRuntime, testSnapshot, testStrategyKey, testView } from './test-support';
import type { RiverRequest } from './types';

vi.mock('./live-validation', () => ({ validateLiveFrame: vi.fn() }));

const clients: RiverClient[] = [];

function makePort() {
  return {
    onmessage: null as ((event: MessageEvent) => void) | null,
    onerror: null,
    onmessageerror: null,
    postMessage: vi.fn<(message: RiverRequest) => void>(),
    terminate: vi.fn(),
  };
}

function setup() {
  const game = testGame();
  const ports: ReturnType<typeof makePort>[] = [];
  const client = new RiverClient(() => {
    const port = makePort();
    ports.push(port);
    return port;
  });
  clients.push(client);
  const events: RiverUpdate[] = [];
  const start = () => client.start(game, testOptions, event => events.push(event));
  const send = (body: object, port = ports.at(-1)!) => port.onmessage?.({
    data: { schemaVersion: 1, jobId: port.postMessage.mock.calls[0][0].jobId, gameKey: testKey, strategyKey: testStrategyKey, ...body },
  } as MessageEvent);
  const complete = () => send({ kind: 'complete', snapshot: testSnapshot(game), view: testView(game), runtime: testRuntime });
  return { client, ports, events, game, start, send, complete };
}

function frame(): LiveFrame {
  const game = testGame();
  const { state, actions } = testView(game);
  return { hero: 0, heroKey: game.ranges[0][0].comboKey, opponentKey: null, startPath: [], path: [],
    state, actions, ranges: game.ranges, opponentRange: game.ranges[1], feedback: [], settlement: null };
}

const deal = { kind: 'deal', hero: 0, path: [] } satisfies LiveCommand;
const act = { kind: 'act', actionId: 'check', path: [] } satisfies LiveCommand;

afterEach(() => {
  for (const client of clients.splice(0)) client.dispose();
  vi.mocked(validateLiveFrame).mockReset();
});

describe('qualified live postflop worker transport', () => {
  it('pins live commands to the qualified job and excludes competing requests', () => {
    const f = setup();
    f.start();
    expect(() => f.client.live(deal)).toThrow('No qualified');
    f.complete();
    f.client.view([]);
    expect(() => f.client.live(deal)).toThrow('already running');
    f.send({ kind: 'view', requestId: 1, view: testView() });

    f.client.live(deal);
    const port = f.ports[0];
    expect(port.postMessage).toHaveBeenLastCalledWith({ schemaVersion: 1, kind: 'live',
      jobId: port.postMessage.mock.calls[0][0].jobId, gameKey: testKey, strategyKey: testStrategyKey, requestId: 2, command: deal });
    expect(() => f.client.live(act)).toThrow('already running');
    expect(() => f.client.view([])).toThrow('already running');
    expect(() => f.client.audit()).toThrow('already running');
    expect(() => f.client.activatePolicy(f.game, testSnapshot(f.game), [])).toThrow('already running');
    expect(port.postMessage).toHaveBeenCalledTimes(3);
  });

  it('validates a current frame with the original command and previous accepted frame', () => {
    const f = setup();
    f.start();
    f.complete();
    const command: LiveCommand = { ...deal, path: [] };
    f.client.live(command);
    command.path.push('check');
    const first = frame();
    f.send({ kind: 'live', requestId: 1, frame: first });
    expect(validateLiveFrame).toHaveBeenLastCalledWith(first, f.game, deal, null);
    expect(f.events.at(-1)).toMatchObject({ kind: 'live', requestId: 1, frame: first });
    const accepted = structuredClone(first);
    first.path.push('check');

    f.client.live(act);
    const next = frame();
    f.send({ kind: 'live', requestId: 2, frame: next });
    expect(validateLiveFrame).toHaveBeenLastCalledWith(next, f.game, act, accepted);
    f.client.live(deal);
    f.send({ kind: 'live', requestId: 3, frame: accepted });
    expect(validateLiveFrame).toHaveBeenLastCalledWith(accepted, f.game, deal, null);
  });

  it('ignores stale jobs and requests and drops duplicate frames', () => {
    const f = setup();
    f.start();
    f.complete();
    f.client.live(deal);
    const first = { kind: 'live', requestId: 1, frame: frame() };
    f.send(first);
    const count = f.events.length;
    f.send(first);
    f.client.live(act);
    f.send(first);
    f.send({ ...first, requestId: 2, jobId: Number.MAX_SAFE_INTEGER });
    expect(f.events).toHaveLength(count);
    expect(validateLiveFrame).toHaveBeenCalledOnce();

    f.start();
    f.complete();
    f.client.live(act);
    const replacementCount = f.events.length;
    f.send(first, f.ports[0]);
    expect(f.events).toHaveLength(replacementCount);
    expect(f.ports[0].terminate).toHaveBeenCalledOnce();
    f.send(first);
    expect(validateLiveFrame).toHaveBeenLastCalledWith(first.frame, f.game, act, null);
  });

  it('clears a refused hand while retaining the qualified game for a fresh deal', () => {
    const f = setup();
    f.start();
    f.complete();
    f.client.live(deal);
    const first = frame();
    f.send({ kind: 'live', requestId: 1, frame: first });
    f.client.live(act);
    const refusal = { kind: 'live-unavailable', requestId: 2, reason: 'Action unavailable' };
    f.send(refusal);
    expect(f.events.at(-1)).toMatchObject(refusal);
    expect(f.ports[0].terminate).not.toHaveBeenCalled();

    f.client.live(act);
    const next = frame();
    f.send({ kind: 'live', requestId: 3, frame: next });
    expect(validateLiveFrame).toHaveBeenLastCalledWith(next, f.game, act, null);
    f.client.live(deal);
    expect(f.ports[0].postMessage).toHaveBeenLastCalledWith(expect.objectContaining({ kind: 'live', requestId: 4, command: deal }));
  });

  it('ends a pending live hand without releasing the qualified policy or its navigation', () => {
    const f = setup();
    f.start();
    f.complete();
    f.client.live(deal);
    f.send({ kind: 'live', requestId: 1, frame: frame() });
    f.client.live(act);
    f.client.endLive();
    const port = f.ports[0];
    expect(port.postMessage).toHaveBeenLastCalledWith({ schemaVersion: 1, kind: 'end-live',
      jobId: port.postMessage.mock.calls[0][0].jobId, gameKey: testKey, strategyKey: testStrategyKey, requestId: 3 });
    const count = f.events.length;
    f.send({ kind: 'live', requestId: 2, frame: frame() });
    expect(f.events).toHaveLength(count);
    expect(port.terminate).not.toHaveBeenCalled();

    f.client.view([]);
    f.client.endLive();
    expect(port.postMessage).toHaveBeenLastCalledWith(expect.objectContaining({ kind: 'view', requestId: 4 }));
    f.send({ kind: 'view', requestId: 4, view: testView() });
    expect(f.events.at(-1)?.kind).toBe('view');
    f.client.live(act);
    const next = frame();
    f.send({ kind: 'live', requestId: 5, frame: next });
    expect(validateLiveFrame).toHaveBeenLastCalledWith(next, f.game, act, null);
  });

  it('resets the live frame when adopting a retained policy and uses its new identity', () => {
    const f = setup();
    f.start();
    f.complete();
    f.client.live(deal);
    f.send({ kind: 'live', requestId: 1, frame: frame() });
    const replacement = { ...testSnapshot(f.game), gameKey: 'c'.repeat(64), strategyKey: 'd'.repeat(64) };
    const view = { ...testView(f.game), gameKey: replacement.gameKey, strategyKey: replacement.strategyKey };
    f.client.activatePolicy(f.game, replacement, []);
    f.send({ kind: 'policy-activated', requestId: 2, snapshot: replacement, view, runtime: testRuntime });
    f.client.live(act);
    expect(f.ports[0].postMessage).toHaveBeenLastCalledWith(expect.objectContaining({ kind: 'live', requestId: 3,
      gameKey: replacement.gameKey, strategyKey: replacement.strategyKey }));
    const next = frame();
    f.send({ kind: 'live', requestId: 3, gameKey: replacement.gameKey, strategyKey: replacement.strategyKey, frame: next });
    expect(validateLiveFrame).toHaveBeenLastCalledWith(next, f.game, act, null);
  });

  it.each([
    ['future request', { requestId: 2 }],
    ['changed game', { gameKey: 'c'.repeat(64) }],
    ['changed strategy', { strategyKey: 'd'.repeat(64) }],
    ['unexpected reply kind', { kind: 'view' }],
    ['empty refusal', { kind: 'live-unavailable', reason: '' }],
  ])('terminates the worker before forwarding a live response with %s', (_, change) => {
    const f = setup();
    f.start();
    f.complete();
    f.client.live(deal);
    f.send({ kind: 'live', requestId: 1, frame: frame(), ...change });
    expect(f.events.at(-1)?.kind).toBe('error');
    expect(f.ports[0].terminate).toHaveBeenCalledOnce();
    expect(validateLiveFrame).not.toHaveBeenCalled();
  });

  it('terminates the worker when frame validation fails', () => {
    vi.mocked(validateLiveFrame).mockImplementationOnce(() => { throw new Error('Invalid live frame'); });
    const f = setup();
    f.start();
    f.complete();
    f.client.live(deal);
    f.send({ kind: 'live', requestId: 1, frame: frame() });
    expect(f.events.at(-1)).toMatchObject({ kind: 'error', message: 'Invalid live frame' });
    expect(f.ports[0].terminate).toHaveBeenCalledOnce();
  });
});
