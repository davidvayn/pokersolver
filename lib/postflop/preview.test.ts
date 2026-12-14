import { afterEach, describe, expect, it, vi } from 'vitest';
import { previewGame } from './preview';
import { testGame, testKey, testOptions } from './test-support';

class PreviewPort {
  terminate = vi.fn();
  postMessage = vi.fn();
  onmessage!: (event: { data: unknown }) => void;
}
const plan = {
  schemaVersion: 1, gameKey: testKey, workerThreads: 0, estimatedPeakBytes: 600_000_000,
  memoryBudgetBytes: testOptions.memoryBudgetBytes, fits: false, maximumPrivateRows: 1,
  comboActionCellsUpperBound: 12, publicNodesUpperBound: 4,
};
const reply = {
  schemaVersion: 1, jobId: 1, kind: 'plan', plan,
  rootActions: [{ id: 'check', kind: 'check', target: null, allIn: false }],
};
function setup() {
  const worker = new PreviewPort();
  vi.stubGlobal('Worker', class { constructor() { return worker; } });
  const controller = new AbortController();
  const game = testGame();
  const result = previewGame(game, testOptions, controller.signal);
  return { worker, result, controller, game };
}
afterEach(() => { vi.unstubAllGlobals(); vi.useRealTimers(); });
describe('memory and action preview', () => {
  it('reports a refusal before allocating a solve', async () => {
    const { worker, result, game } = setup();
    expect(worker.postMessage).toHaveBeenCalledWith({ schemaVersion: 1, jobId: 1, kind: 'preview', game, options: testOptions });
    worker.onmessage({ data: reply });
    await expect(result).resolves.toEqual({ ...plan, rootActions: reply.rootActions });
    expect(worker.terminate).toHaveBeenCalledOnce();
  });
  it('terminates abandoned drafts and never accepts a late plan', async () => {
    const { worker, controller, result } = setup();
    controller.abort();
    worker.onmessage({ data: reply });
    await expect(result).rejects.toMatchObject({ name: 'AbortError' });
    expect(worker.terminate).toHaveBeenCalledOnce();
  });
  it('releases the draft if an asset or worker never responds', async () => {
    vi.useFakeTimers();
    const { worker, result } = setup();
    vi.advanceTimersByTime(10_000);
    await expect(result).rejects.toThrow('timed out');
    expect(worker.terminate).toHaveBeenCalledOnce();
  });
  it.each([
    { jobId: 2 }, { plan: { ...plan, fits: true } }, { plan: { ...plan, workerThreads: 16 } },
    { plan: { ...plan, memoryBudgetBytes: 100_000_000 } }, { rootActions: [] },
    { rootActions: [{ ...reply.rootActions[0], id: 'wager:1' }] }, { kind: 'error', message: 'tree-limit' },
  ])('rejects a failed or malformed response %j', async change => {
    const { worker, result } = setup();
    worker.onmessage({ data: { ...reply, ...change } });
    await expect(result).rejects.toThrow();
    expect(worker.terminate).toHaveBeenCalledOnce();
  });
});
