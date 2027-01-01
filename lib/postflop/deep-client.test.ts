import { afterEach, describe, expect, it, vi } from 'vitest';
import { comboKey, parseBoard } from '@/lib/cards';
import { buildDeepSetupAsync } from './deep-client';
import type { DeepSetupInput } from './deep-setup-model';

const input = { depth: 100, line: 'single', board: 'Ah7d2s', seed: 9, support: 32 } as const;
const board = parseBoard(input.board);
const result = { metadata: { ...input, board }, draft: { board, oopRange: '77', ipRange: '88' }, game: { board } };
const manual = { depth: 100, decision: 'vsOpen', action: 'call', taken: 70, opportunities: 100 } as const;
const preset = { profile: 'loosePassive' } as const;

function setup(request: DeepSetupInput = input) {
  const worker = { terminate: vi.fn(), postMessage: vi.fn(), onmessage: (_event: { data: unknown }) => {} };
  vi.stubGlobal('Worker', class { constructor() { return worker; } });
  const controller = new AbortController();
  const pending = buildDeepSetupAsync(request, controller.signal);
  return { worker, controller, pending };
}

function withAdjustment(evidence: NonNullable<DeepSetupInput['opponent']>['evidence'], seat: 0 | 1 = 0) {
  return { ...result, metadata: { ...result.metadata, adjustment: { seat, evidence, status: 'wider' } } };
}

afterEach(() => { vi.unstubAllGlobals(); vi.useRealTimers(); });

describe('preflop range preparation worker', () => {
  it('delivers the selected study and releases the disposable worker', async () => {
    const { worker, pending } = setup();
    expect(worker.postMessage).toHaveBeenCalledWith(input);
    worker.onmessage({ data: { ok: true, result } });
    await expect(pending).resolves.toEqual(result);
    expect(worker.terminate).toHaveBeenCalledOnce();
  });
  it('drops an abandoned selection even if a valid reply arrives', async () => {
    const { controller, worker, pending } = setup();
    controller.abort();
    worker.onmessage({ data: { ok: true, result } });
    await expect(pending).rejects.toMatchObject({ name: 'AbortError' });
    expect(worker.terminate).toHaveBeenCalledOnce();
  });
  it.each([
    null,
    { ok: false, message: 'Invalid cards' },
    { ok: true, result: { ...result, metadata: { ...result.metadata, depth: 200 } } },
    { ok: true, result: { ...result, metadata: { ...result.metadata, line: 'threeBet' } } },
    { ok: true, result: { ...result, metadata: { ...result.metadata, board: [...board].reverse() } } },
    { ok: true, result: { ...result, draft: { ...result.draft, board: [...board].reverse() } } },
    { ok: true, result: { ...result, game: { board: [...board].reverse() } } },
    { ok: true, result: withAdjustment(manual) },
    { ok: true, result: { ...result, hero: { seat: 0, comboKey: 0 } } },
  ])('rejects failed or inconsistent replies', async data => {
    const { worker, pending } = setup();
    worker.onmessage({ data });
    await expect(pending).rejects.toThrow();
    expect(worker.terminate).toHaveBeenCalledOnce();
  });
  it.each([manual, preset])('accepts matching opponent read %#', async evidence => {
    const { worker, pending } = setup({ ...input, opponent: { seat: 0, evidence } });
    const adjusted = withAdjustment(evidence);
    worker.onmessage({ data: { ok: true, result: adjusted } });
    await expect(pending).resolves.toEqual(adjusted);
  });
  it.each([
    [manual, withAdjustment({ ...manual, depth: 200 })],
    [manual, withAdjustment({ ...manual, decision: 'open' })],
    [manual, withAdjustment({ ...manual, action: 'raise' })],
    [manual, withAdjustment({ ...manual, taken: 71 })],
    [manual, withAdjustment({ ...manual, opportunities: 101 })],
    [manual, withAdjustment(manual, 1)],
    [manual, withAdjustment(preset)],
    [manual, result],
    [preset, withAdjustment({ profile: 'lag' })],
  ] as const)('rejects a different or missing opponent read %#', async (evidence, changed) => {
    const { worker, pending } = setup({ ...input, opponent: { seat: 0, evidence } });
    worker.onmessage({ data: { ok: true, result: changed } });
    await expect(pending).rejects.toThrow(/did not match/);
  });
  it.each(['exact', 'other seat', 'other combo', 'missing combo', 'missing hero'] as const)('checks the requested exact hero against the returned ranges (%s)', async variant => {
    const cards = 'As Kd';
    const seat = 1;
    const [a, b] = parseBoard(cards);
    const key = comboKey(a, b);
    const { worker, pending } = setup({ ...input, hero: { seat, cards } });
    const hero = variant === 'missing hero' ? undefined : { seat: variant === 'other seat' ? 0 : seat, comboKey: variant === 'other combo' ? key - 1 : key };
    const ranges = [[], [{ comboKey: key, weight: variant === 'missing combo' ? 0 : 1 }]];
    const selected = { ...result, hero, game: { board, ranges } };
    worker.onmessage({ data: { ok: true, result: selected } });
    if (variant === 'exact') await expect(pending).resolves.toEqual(selected);
    else await expect(pending).rejects.toThrow(/did not match/);
  });
  it('terminates a stalled setup without starting a solve', async () => {
    vi.useFakeTimers();
    const { worker, pending } = setup();
    vi.advanceTimersByTime(15_000);
    await expect(pending).rejects.toThrow('timed out');
    expect(worker.terminate).toHaveBeenCalledOnce();
  });
});
