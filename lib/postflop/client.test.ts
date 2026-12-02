import { afterEach, describe, expect, it, vi } from 'vitest';
import { RiverClient, type RiverUpdate } from './client';
import { benchmarkGame } from './fixtures';
const key = 'a'.repeat(64), strategyKey = 'b'.repeat(64);
const qualified = { qualified: true, nashConvBb: 0.01, requestedTargetBb: 0.05 };
function setup() {
  const ports: Array<Worker & { postMessage: ReturnType<typeof vi.fn>; terminate: ReturnType<typeof vi.fn> }> = [];
  const client = new RiverClient(() => { const port = { onmessage: null, onerror: null, onmessageerror: null, postMessage: vi.fn(), terminate: vi.fn() } as unknown as (typeof ports)[number]; ports.push(port); return port; });
  const events: RiverUpdate[] = [];
  const start = () => client.start(benchmarkGame('river-rainbow'), { targetPotFraction: 0.005, memoryBudgetBytes: 536870912 }, e => events.push(e));
  const send = (value: object, index = ports.length - 1) => ports[index].onmessage?.call(ports[index], { data: { schemaVersion: 1, jobId: ports[index].postMessage.mock.calls[0][0].jobId, gameKey: key, ...value } } as MessageEvent);
  return { client, events, ports, start, send };
}
afterEach(() => vi.useRealTimers());
describe('river worker lifecycle', () => {
  it('warns at ten seconds without cancelling, then can finish', () => {
    vi.useFakeTimers(); const f = setup(); f.start(); vi.advanceTimersByTime(10_001);
    expect(f.events.at(-1)?.kind).toBe('overrun'); expect(f.ports[0].terminate).not.toHaveBeenCalled();
    f.send({ kind: 'complete', snapshot: { gameKey: key, strategyKey, quality: qualified }, view: { gameKey: key, strategyKey } });
    expect(f.events.at(-1)?.kind).toBe('complete'); f.client.dispose();
  });
  it('terminates replacement, cancellation and disposal, rejecting stale callbacks', () => {
    vi.useFakeTimers(); const f = setup(); f.start(); f.start(); expect(f.ports[0].terminate).toHaveBeenCalledOnce();
    const size = f.events.length; f.send({ kind: 'progress' }, 0); expect(f.events).toHaveLength(size);
    f.client.cancel(); expect(f.ports[1].terminate).toHaveBeenCalledOnce(); expect(f.events.at(-1)?.kind).toBe('cancelled');
    f.start(); const count = f.events.length; f.client.dispose(); vi.advanceTimersByTime(20_000); expect(f.events).toHaveLength(count); expect(f.ports[2].terminate).toHaveBeenCalledOnce();
  });
  it('fails closed on unqualified, wrong-game, malformed and crashed workers', () => {
    for (const value of [{ kind: 'complete', snapshot: { quality: { qualified: false } } }, { kind: 'complete', snapshot: { gameKey: key, strategyKey, quality: { ...qualified, nashConvBb: Infinity } }, view: { gameKey: key, strategyKey } }, { schemaVersion: 9, kind: 'progress' }, { gameKey: 'bad', kind: 'progress' }]) {
      const f = setup(); f.start(); f.send(value); expect(f.events.at(-1)?.kind).toBe('error'); expect(f.ports[0].terminate).toHaveBeenCalledOnce();
    }
    const f = setup(); f.start(); f.ports[0].onmessageerror?.call(f.ports[0], {} as MessageEvent); expect(f.events.at(-1)?.kind).toBe('error');
  });
  it('pins navigation to the same policy and ignores out-of-order views', () => {
    const f = setup(); expect(() => f.client.view([])).toThrow(); f.start();
    f.send({ kind: 'complete', snapshot: { gameKey: key, strategyKey, quality: qualified }, view: { gameKey: key, strategyKey } });
    f.client.view(['check']); f.client.view([]);
    const count = f.events.length; f.send({ kind: 'view', requestId: 1, view: { gameKey: key, strategyKey } }); expect(f.events).toHaveLength(count);
    f.send({ kind: 'view', requestId: 2, view: { gameKey: key, strategyKey } }); expect(f.events.at(-1)?.kind).toBe('view');
    f.send({ kind: 'view', requestId: 2, view: { gameKey: key, strategyKey: 'c'.repeat(64) } }); expect(f.events.at(-1)?.kind).toBe('error');
    f.client.dispose();
  });
});
