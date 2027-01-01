import { comboKey, parseBoard } from '@/lib/cards';
import type { DeepOpponentRead } from '@/lib/preflop/adaptive-deep-model';
import { assertFullDeepSetup, exactDeepRangeText, hasLegacyDeepSampling, prepareDeepDraftGame, type DeepSetupInput, type DeepSetupResult } from './deep-setup-model';
import { cardsForCombo } from './live-ranges';

export type DeepSetupReply =
  | { ok: true; result: DeepSetupResult }
  | { ok: false; message: string };

function sameCards(actual: number[] | undefined, expected: number[]): boolean {
  return Array.isArray(actual) && actual.length === expected.length && expected.every((card, index) => actual[index] === card);
}

function sameOpponentRead(actual: DeepOpponentRead | undefined, expected: DeepOpponentRead): boolean {
  if (typeof actual !== 'object' || actual === null) return false;
  if ('profile' in expected) return 'profile' in actual && actual.profile === expected.profile;
  return !('profile' in actual) && actual.depth === expected.depth && actual.decision === expected.decision &&
    actual.action === expected.action && actual.taken === expected.taken && actual.opportunities === expected.opportunities;
}

function matchesRange(
  range: DeepSetupResult['game']['ranges'][0], board: number[], text: string, available: number, used: number,
): boolean {
  if (!Array.isArray(range) || !range.length || range.length !== available || range.length !== used) return false;
  const weights = new Map<number, number>();
  for (const { comboKey: key, weight } of range) {
    if (weights.has(key) || !Number.isFinite(weight) || weight <= 0 || weight > 1 ||
        cardsForCombo(key).some(card => board.includes(card))) return false;
    weights.set(key, weight);
  }
  return exactDeepRangeText(weights) === text;
}

function matchesSetup(result: DeepSetupResult | undefined, input: DeepSetupInput): boolean {
  const metadata = result?.metadata;
  if (typeof metadata !== 'object' || metadata === null || metadata.depth !== input.depth || metadata.line !== input.line ||
      (input.expanded === true ? metadata.expanded !== true : Object.hasOwn(metadata, 'expanded')) || hasLegacyDeepSampling(metadata) ||
      'retainedWeightFraction' in metadata || !result?.draft || !result.game) return false;

  const { opponent } = input;
  const { adjustment } = metadata;
  if (opponent) {
    if (adjustment?.seat !== opponent.seat || !sameOpponentRead(adjustment.evidence, opponent.evidence) ||
        (adjustment.status !== 'baseline' && adjustment.status !== 'wider')) return false;
  } else if (adjustment !== undefined) return false;

  try {
    const board = parseBoard(input.board);
    if (board.length !== 3 || new Set(board).size !== 3 || !sameCards(metadata.board, board) ||
        !sameCards(result.draft.board, board) || !sameCards(result.game.board, board)) return false;
    const { ranges } = result.game;
    const { availableCombos, usedCombos } = metadata;
    if (!Array.isArray(ranges) || ranges.length !== 2 || !Array.isArray(availableCombos) || availableCombos.length !== 2 ||
        !Array.isArray(usedCombos) || usedCombos.length !== 2 ||
        !matchesRange(ranges[0], board, result.draft.oopRange, availableCombos[0], usedCombos[0]) ||
        !matchesRange(ranges[1], board, result.draft.ipRange, availableCombos[1], usedCombos[1])) return false;
    const { potBb, stackBb } = metadata;
    if (typeof potBb !== 'number' || typeof stackBb !== 'number' || potBb <= 0 || stackBb <= 0 || potBb / 2 + stackBb !== input.depth) return false;
    const expected = prepareDeepDraftGame({
      board, pot: String(potBb), oopStack: String(stackBb), ipStack: String(stackBb),
      oopRange: result.draft.oopRange, ipRange: result.draft.ipRange,
    }, input.expanded);
    if (JSON.stringify(expected.game) !== JSON.stringify(result.game) || JSON.stringify(expected.draft) !== JSON.stringify(result.draft)) return false;
    if (!input.hero) return result.hero === undefined;

    const { seat, cards } = input.hero;
    if (seat !== 0 && seat !== 1) return false;
    const [a, b, ...rest] = parseBoard(cards);
    if (b === undefined || a === b || rest.length || board.includes(a) || board.includes(b)) return false;
    const key = comboKey(a, b);
    return result.hero?.seat === seat && result.hero.comboKey === key && ranges[seat].some(row => row.comboKey === key) &&
      ranges[seat === 0 ? 1 : 0].some(row => cardsForCombo(row.comboKey).every(card => card !== a && card !== b));
  } catch {
    return false;
  }
}

/** Each preparation owns its worker. Editing or leaving the form discards
 * the request without replacing a previously qualified study. */
export async function buildDeepSetupAsync(input: DeepSetupInput, signal: AbortSignal): Promise<DeepSetupResult> {
  signal.throwIfAborted();
  assertFullDeepSetup(input);
  const worker = new Worker(new URL('./deep-worker.ts', import.meta.url), { type: 'module' });
  let cleanup = () => {};
  try {
    return await new Promise<DeepSetupResult>((resolve, reject) => {
      const abort = () => reject(signal.reason);
      signal.addEventListener('abort', abort);
      const timer = setTimeout(() => reject(new Error('Range preparation timed out. Try again.')), 15_000);
      cleanup = () => {
        signal.removeEventListener('abort', abort);
        clearTimeout(timer);
      };
      worker.onerror = event => {
        event.preventDefault();
        reject(new Error(event.message || 'The range worker could not start.'));
      };
      worker.onmessageerror = () => reject(new Error('Unreadable range preparation result'));
      worker.onmessage = ({ data }: MessageEvent<DeepSetupReply>) => {
        if (data?.ok === false && typeof data.message === 'string') return reject(new Error(data.message));
        if (data?.ok !== true || !matchesSetup(data.result, input)) {
          return reject(new Error('The prepared game did not match this setup.'));
        }
        resolve(data.result);
      };
      worker.postMessage(input);
    });
  } finally {
    cleanup();
    worker.terminate();
  }
}
