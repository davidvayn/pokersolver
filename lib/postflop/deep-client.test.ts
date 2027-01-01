import { afterEach, describe, expect, it, vi } from 'vitest';
import { comboKey, parseBoard } from '@/lib/cards';
import { buildDeepSetupAsync } from './deep-client';
import { buildDeepSetup } from './deep-setup';
import { exactDeepRangeText, type DeepSetupInput } from './deep-setup-model';
import { riverGame } from './study';

const input = { depth: 100, line: 'single', board: 'Ah7d2s' } as const;
const board = parseBoard(input.board);
const result = buildDeepSetup(input);
const expandedInput = { ...input, expanded: true };
const expandedResult = buildDeepSetup(expandedInput);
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
  it('delivers the full weighted study and releases the disposable worker', async () => {
    const { worker, pending } = setup();
    expect(worker.postMessage).toHaveBeenCalledWith(input);
    worker.onmessage({ data: { ok: true, result } });
    await expect(pending).resolves.toEqual(result);
    expect(worker.terminate).toHaveBeenCalledOnce();
  });
  it('delivers the matching expanded game and its editable draft', async () => {
    const { worker, pending } = setup(expandedInput);
    expect(worker.postMessage).toHaveBeenCalledWith(expandedInput);
    worker.onmessage({ data: { ok: true, result: expandedResult } });
    await expect(pending).resolves.toEqual(expandedResult);
    expect(worker.terminate).toHaveBeenCalledOnce();
  });
  it.each([
    [expandedInput, result],
    [input, expandedResult],
    [{ ...input, expanded: false }, expandedResult],
    [input, { ...result, metadata: { ...result.metadata, expanded: false } }],
    [expandedInput, { ...result, metadata: { ...result.metadata, expanded: true } }],
    [expandedInput, { ...expandedResult, metadata: { ...expandedResult.metadata, expanded: 'true' } }],
  ] as const)('rejects a stale or malformed betting mode reply %#', async (request, changed) => {
    const { worker, pending } = setup(request);
    worker.onmessage({ data: { ok: true, result: changed } });
    await expect(pending).rejects.toThrow(/did not match/);
    expect(worker.terminate).toHaveBeenCalledOnce();
  });
  it('rejects a different expanded grid even when its game and draft agree', async () => {
    const draft = { ...expandedResult.draft, flopOopRaise: '66%' };
    const { worker, pending } = setup(expandedInput);
    worker.onmessage({ data: { ok: true, result: { ...expandedResult, draft, game: riverGame(draft) } } });
    await expect(pending).rejects.toThrow(/did not match/);
  });
  it('rejects a malformed mode before creating a worker', async () => {
    const worker = vi.fn();
    vi.stubGlobal('Worker', worker);
    const request = { ...input, expanded: 1 } as unknown as DeepSetupInput;
    await expect(buildDeepSetupAsync(request, new AbortController().signal)).rejects.toThrow(/Invalid preflop betting mode/);
    expect(worker).not.toHaveBeenCalled();
  });
  it('rejects stale sampled requests before creating a worker', async () => {
    const worker = vi.fn();
    vi.stubGlobal('Worker', worker);
    const obsolete = { ...input, support: 128, seed: 9 };
    await expect(buildDeepSetupAsync(obsolete, new AbortController().signal)).rejects.toThrow(/Refresh the preflop setup/);
    expect(worker).not.toHaveBeenCalled();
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
    { ok: true, result: { ...result, game: { ...result.game, board: [...board].reverse() } } },
    { ok: true, result: { ...result, metadata: { ...result.metadata, support: 32, seed: 9 } } },
    { ok: true, result: { ...result, metadata: { ...result.metadata, usedCombos: [32, 32] } } },
    { ok: true, result: withAdjustment(manual) },
    { ok: true, result: { ...result, hero: { seat: 0, comboKey: 0 } } },
  ])('rejects failed or inconsistent replies', async data => {
    const { worker, pending } = setup();
    worker.onmessage({ data });
    await expect(pending).rejects.toThrow();
    expect(worker.terminate).toHaveBeenCalledOnce();
  });
  it('rejects a sample even when the draft and used count describe it exactly', async () => {
    const [oop, ip] = result.game.ranges;
    const subset = oop.slice(1);
    const sampled = {
      ...result,
      draft: { ...result.draft, oopRange: exactDeepRangeText(new Map(subset.map(({ comboKey, weight }) => [comboKey, weight]))) },
      game: { ...result.game, ranges: [subset, ip] },
      metadata: { ...result.metadata, usedCombos: [subset.length, ip.length] },
    };
    const { worker, pending } = setup();
    worker.onmessage({ data: { ok: true, result: sampled } });
    await expect(pending).rejects.toThrow(/did not match/);
  });
  it('rejects modified weights and duplicate combo keys', async () => {
    const [oop, ip] = result.game.ranges;
    const [first, second, ...rest] = oop;
    for (const changed of [[{ ...first, weight: first.weight / 2 }, second, ...rest], [first, first, ...rest]]) {
      const badRange = { ...result, game: { ...result.game, ranges: [changed, ip] } };
      const { worker, pending } = setup();
      worker.onmessage({ data: { ok: true, result: badRange } });
      await expect(pending).rejects.toThrow(/did not match/);
    }
  });
  it.each([manual, preset])('accepts matching opponent read %#', async evidence => {
    const request = { ...input, opponent: { seat: 0, evidence } } as const;
    const { worker, pending } = setup(request);
    const adjusted = buildDeepSetup(request);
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
    const request: DeepSetupInput = { ...input, hero: { seat, cards } };
    const { worker, pending } = setup(request);
    const hero = variant === 'missing hero' ? undefined : { seat: variant === 'other seat' ? 0 : seat, comboKey: variant === 'other combo' ? key - 1 : key };
    const [oop, ip] = result.game.ranges;
    const remaining = ip.filter(row => row.comboKey !== key);
    const selected = variant === 'missing combo' ? {
      ...result, hero,
      draft: { ...result.draft, ipRange: exactDeepRangeText(new Map(remaining.map(({ comboKey, weight }) => [comboKey, weight]))) },
      metadata: { ...result.metadata, usedCombos: [oop.length, remaining.length], availableCombos: [oop.length, remaining.length] },
      game: { ...result.game, ranges: [oop, remaining] },
    } : { ...result, hero };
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
