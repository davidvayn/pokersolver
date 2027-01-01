import type { DeepOpponentEvidence, DeepOpponentSeat } from './adaptive-deep-model';
import type { DeepDepth, DeepLine } from './deep';
import { OpponentObservations } from './opponent-observations';
import type { CompletedOpponentHand, PublicPreflopAction } from './opponent-observations';

const SLUMBOT_DEPTH = 200;
const SLUMBOT_CHIPS_PER_BB = 100;
const SLUMBOT_STACK = SLUMBOT_DEPTH * SLUMBOT_CHIPS_PER_BB;
const LINES: readonly DeepLine[] = ['single', 'threeBet', 'fourBet', 'fiveBet'];
const DEPTHS: readonly DeepDepth[] = [100, 200];
const SEATS: readonly DeepOpponentSeat[] = [0, 1];

function isRecord(value: unknown): value is Record<string, unknown> {
  return value !== null && typeof value === 'object' && !Array.isArray(value);
}

function isSeat(value: unknown): value is DeepOpponentSeat {
  return value === 0 || value === 1;
}

function otherSeat(seat: DeepOpponentSeat): DeepOpponentSeat {
  return seat === 0 ? 1 : 0;
}

function readPublicAction(value: unknown): PublicPreflopAction {
  if (!isRecord(value) || !isSeat(value.seat)) throw new Error('Invalid public action seat.');
  const { seat, kind } = value;
  if (kind === 'check' || kind === 'call' || kind === 'fold') {
    if (Object.hasOwn(value, 'raiseToBb')) throw new Error('Only a raise can carry a raise-to amount.');
    return { seat, kind };
  }
  if (kind === 'raise' && typeof value.raiseToBb === 'number') return { seat, kind, raiseToBb: value.raiseToBb };
  throw new Error('Invalid public action kind or amount.');
}

function readPublicHand(row: Record<string, unknown>, opponentId: string): CompletedOpponentHand {
  const { handId, depth, opponentSeat, actions } = row;
  if (typeof handId !== 'string' || (depth !== 100 && depth !== 200) || !isSeat(opponentSeat) || !Array.isArray(actions)) {
    throw new Error('Expected handId, depth, opponentSeat and preflop actions.');
  }
  return { opponentId, handId, depth, opponentSeat, actions: actions.map(readPublicAction) };
}

function declaredOpponent(row: Record<string, unknown>): string | null {
  if (!Object.hasOwn(row, 'opponentId')) return null;
  const { opponentId } = row;
  if (typeof opponentId !== 'string' || !opponentId.trim()) throw new Error('Invalid opponent identifier.');
  return opponentId.trim();
}

/** Decode the public betting string through the result. Only preflop actions leave this function. */
function readSlumbotActions(history: string): PublicPreflopAction[] {
  const streets = history.split('/');
  const preflopActions: PublicPreflopAction[] = [];
  let committed = 0;
  if (streets.length > 4) throw new Error('Too many betting streets.');
  for (const [street, text] of streets.entries()) {
    const tokens = text.match(/b\d+|[kcf]/g);
    if (!tokens || tokens.join('') !== text) throw new Error('Invalid betting history.');
    const preflop = street === 0;
    const wagers = preflop ? [SLUMBOT_CHIPS_PER_BB, SLUMBOT_CHIPS_PER_BB / 2] : [0, 0];
    const remainingStack = SLUMBOT_STACK - committed;
    let actor: DeepOpponentSeat = preflop ? 1 : 0;
    let lastRaise = SLUMBOT_CHIPS_PER_BB;
    let closed = false;
    for (const [index, token] of tokens.entries()) {
      if (closed) throw new Error('Unexpected action after betting closed.');
      const facing = wagers[otherSeat(actor)];
      const toCall = facing - wagers[actor];
      let action: PublicPreflopAction;
      if (token.startsWith('b')) {
        const target = Number(token.slice(1));
        const minRaise = Math.min(lastRaise, remainingStack - facing);
        if (!Number.isSafeInteger(target) || target <= facing || target > remainingStack || target - facing < minRaise) {
          throw new Error('Illegal wager.');
        }
        lastRaise = target - facing;
        wagers[actor] = target;
        action = { seat: actor, kind: 'raise', raiseToBb: target / SLUMBOT_CHIPS_PER_BB };
      } else if (token === 'f') {
        if (toCall <= 0 || index !== tokens.length - 1 || street !== streets.length - 1) throw new Error('Illegal fold.');
        if (preflop) preflopActions.push({ seat: actor, kind: 'fold' });
        return preflopActions;
      } else if (token === 'c') {
        if (toCall <= 0) throw new Error('Illegal call.');
        wagers[actor] = facing;
        closed = !preflop || index > 0;
        action = { seat: actor, kind: 'call' };
      } else {
        if (toCall !== 0) throw new Error('Illegal check.');
        closed = index > 0;
        action = { seat: actor, kind: 'check' };
      }
      if (preflop) preflopActions.push(action);
      actor = otherSeat(actor);
    }
    if (!closed) throw new Error('Betting street is incomplete.');
    committed += wagers[actor];
    if (committed === SLUMBOT_STACK) {
      const runout = streets.slice(street + 1);
      if (runout.length && (streets.length !== 4 || runout.some(Boolean))) throw new Error('Illegal all-in runout.');
      return preflopActions;
    }
  }
  if (streets.length !== 4) throw new Error('Hand has no result.');
  return preflopActions;
}

function readSlumbotHand(row: Record<string, unknown>, opponentId: string): CompletedOpponentHand {
  const { action, client_pos: clientSeat, no } = row;
  if (typeof action !== 'string' || !isSeat(clientSeat) || typeof no !== 'number' || !Number.isSafeInteger(no) || no < 1) {
    throw new Error('Expected Slumbot action, client_pos and hand number.');
  }
  return {
    opponentId,
    handId: String(no),
    depth: SLUMBOT_DEPTH,
    opponentSeat: otherSeat(clientSeat),
    actions: readSlumbotActions(action),
  };
}

/** Import a single opponent's completed public hand histories into a new in-memory ledger. */
export function parseOpponentLog(text: string, opponentId: string): OpponentObservations {
  let rows: unknown;
  try {
    rows = JSON.parse(text.trim());
  } catch {
    throw new Error('Expected a JSON array of completed opponent hands.');
  }
  if (!Array.isArray(rows) || rows.length === 0) throw new Error('Expected a nonempty JSON array of completed opponent hands.');

  const ledger = new OpponentObservations();
  let format: 'public' | 'slumbot' | undefined;
  let declaredId: string | null | undefined;
  for (const [index, row] of rows.entries()) {
    try {
      if (!isRecord(row)) throw new Error('Expected a hand record.');
      const kind = Object.hasOwn(row, 'actions') ? 'public' : 'slumbot';
      if (format !== undefined && format !== kind) throw new Error('Mixed hand formats.');
      format = kind;
      if (kind === 'public') {
        const id = declaredOpponent(row);
        if (declaredId !== undefined && id !== declaredId) throw new Error('Inconsistent opponent identifiers.');
        declaredId = id;
      }
      const hand = kind === 'public' ? readPublicHand(row, opponentId) : readSlumbotHand(row, opponentId);
      ledger.recordCompletedHand(hand);
    } catch {
      throw new Error(`Invalid or incomplete opponent hand at row ${index + 1}.`);
    }
  }
  return ledger;
}

/** Read aggregate counters for the supported depths and decisions. */
export function summarizeOpponentLog(text: string): DeepOpponentEvidence[] {
  const opponentId = 'imported-opponent';
  const ledger = parseOpponentLog(text, opponentId);
  const evidence: DeepOpponentEvidence[] = [];
  for (const depth of DEPTHS) {
    for (const line of LINES) {
      for (const seat of SEATS) {
        const row = ledger.evidence(opponentId, depth, line, seat);
        if (row) evidence.push(row);
      }
    }
  }
  return evidence;
}
