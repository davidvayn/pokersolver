import { comboKey, parseBoard } from '@/lib/cards';
import type { DeepOpponentRead } from '@/lib/preflop/adaptive-deep-model';
import type { DeepSetupInput, DeepSetupResult } from './deep-setup-model';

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

function matchesSetup(result: DeepSetupResult | undefined, input: DeepSetupInput): boolean {
  const metadata = result?.metadata;
  if (!metadata || metadata.depth !== input.depth || metadata.line !== input.line || metadata.support !== input.support ||
      metadata.seed !== input.seed || !result?.draft?.oopRange || !result.draft.ipRange || !result.game) return false;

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
    if (!input.hero) return result.hero === undefined;

    const { seat, cards } = input.hero;
    const [a, b, ...rest] = parseBoard(cards);
    if (b === undefined || a === b || rest.length || board.includes(a) || board.includes(b)) return false;
    const key = comboKey(a, b);
    const range = result.game.ranges?.[seat];
    return result.hero?.seat === seat && result.hero.comboKey === key && Array.isArray(range) &&
      range.some(row => row?.comboKey === key && Number.isFinite(row.weight) && row.weight > 0);
  } catch {
    return false;
  }
}

/** Each preparation owns its worker. Editing or leaving the form discards
 * the request without replacing a previously qualified study. */
export async function buildDeepSetupAsync(input: DeepSetupInput, signal: AbortSignal): Promise<DeepSetupResult> {
  signal.throwIfAborted();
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
        if (data?.ok === false) return reject(new Error(data.message));
        if (data?.ok !== true || !matchesSetup(data.result, input)) {
          return reject(new Error('The prepared ranges did not match this setup.'));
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
