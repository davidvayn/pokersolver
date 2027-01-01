import { opponentAction } from './adaptive-deep-model';
import type { DeepOpponentEvidence, DeepOpponentSeat } from './adaptive-deep-model';
import { DEEP_DECISIONS, deepPreflop } from './deep';
import type { DeepAction, DeepDecision, DeepDepth, DeepLine } from './deep';

export type PublicPreflopAction =
  | { seat: DeepOpponentSeat; kind: 'fold' | 'call' | 'check' }
  | { seat: DeepOpponentSeat; kind: 'raise'; raiseToBb: number };

export interface CompletedOpponentHand {
  opponentId: string;
  handId: string;
  depth: DeepDepth;
  opponentSeat: DeepOpponentSeat;
  /** Starts with the BTN's first action. Raise targets are in big blinds after capping to the effective stack. */
  actions: readonly PublicPreflopAction[];
}

interface DecisionCounts {
  opportunities: number;
  taken: Record<DeepAction, number>;
}

interface OpponentRecord {
  handIds: Set<string>;
  depths: Map<DeepDepth, Map<DeepDecision, DecisionCounts>>;
}

const EPSILON_BB = 1e-9;

function identity(value: string, label: string) {
  if (typeof value !== 'string' || !value.trim()) throw new Error(`Enter a ${label}.`);
  return value.trim();
}

function requireDepth(depth: DeepDepth) {
  if (depth !== 100 && depth !== 200) throw new Error('Opponent observations require a 100 or 200 bb effective stack.');
}

function observedDecisions({ depth, opponentSeat, actions }: CompletedOpponentHand) {
  if ((opponentSeat !== 0 && opponentSeat !== 1) || !Array.isArray(actions)) {
    throw new Error('Enter a heads-up opponent seat and a public preflop action list.');
  }

  const observed: Array<{ decision: DeepDecision; kind: DeepAction }> = [];
  let actor: DeepOpponentSeat = 1;
  const committed = [1, 0.5]; // BB, BTN/SB
  let lastFullRaise = 1;
  let complete = false;
  let modeled = true;
  for (const [index, action] of actions.entries()) {
    if (complete || !action || typeof action !== 'object' || action.seat !== actor) {
      throw new Error('Invalid heads-up preflop action order.');
    }
    if (action.kind !== 'raise' && 'raiseToBb' in action) throw new Error('Only raises can specify a raise-to amount.');

    const highest = Math.max(...committed);
    const facing = highest > committed[actor];
    switch (action.kind) {
      case 'raise': {
        const { raiseToBb } = action;
        if (!Number.isFinite(raiseToBb)) throw new Error('Invalid preflop raise-to amount.');
        const increase = raiseToBb - highest;
        if (increase <= EPSILON_BB || raiseToBb > depth ||
            increase + EPSILON_BB < lastFullRaise && raiseToBb !== depth) {
          throw new Error('Invalid preflop raise-to amount.');
        }
        committed[actor] = raiseToBb;
        lastFullRaise = Math.max(lastFullRaise, increase);
        break;
      }
      case 'call':
        if (!facing) throw new Error('A preflop call requires an outstanding wager.');
        committed[actor] = highest;
        complete = index > 0; // The opening limp gives the BB the option to act.
        break;
      case 'fold':
        if (!facing) throw new Error('A preflop fold requires an outstanding wager.');
        complete = true;
        break;
      case 'check':
        if (facing) throw new Error('A preflop check cannot face an outstanding wager.');
        complete = true;
        break;
      default:
        throw new Error('Unsupported public preflop action.');
    }

    if (modeled) {
      const decision = DEEP_DECISIONS[index];
      const chart = deepPreflop(depth, decision);
      if (actor === opponentSeat && action.kind !== 'check') observed.push({ decision, kind: action.kind });
      // Every legal choice contributes to the denominator at a modeled decision.
      // Only the exact modeled raise size reaches the next modeled decision.
      modeled = action.kind === 'raise' && action.raiseToBb === chart.raiseToBb;
    }
    actor = actor === 0 ? 1 : 0;
  }
  if (!complete) throw new Error('The public preflop action list is incomplete.');
  return observed;
}

/** Keeps completed hand IDs and aggregate public action counts in memory. */
export class OpponentObservations {
  private readonly opponents = new Map<string, OpponentRecord>();

  recordCompletedHand(hand: CompletedOpponentHand): boolean {
    const opponentId = identity(hand.opponentId, 'valid opponent ID');
    const handId = identity(hand.handId, 'valid completed hand ID');
    requireDepth(hand.depth);
    const observed = observedDecisions(hand);
    const opponent: OpponentRecord = this.opponents.get(opponentId) ?? { handIds: new Set(), depths: new Map() };
    if (opponent.handIds.has(handId)) return false;

    const decisions = opponent.depths.get(hand.depth) ?? new Map<DeepDecision, DecisionCounts>();
    for (const { decision, kind } of observed) {
      const counts = decisions.get(decision) ?? { opportunities: 0, taken: { fold: 0, call: 0, raise: 0 } };
      counts.opportunities++;
      counts.taken[kind]++;
      decisions.set(decision, counts);
    }
    opponent.depths.set(hand.depth, decisions);
    opponent.handIds.add(handId);
    this.opponents.set(opponentId, opponent);
    return true;
  }

  evidence(opponentId: string, depth: DeepDepth, line: DeepLine, opponentSeat: DeepOpponentSeat): DeepOpponentEvidence | undefined {
    requireDepth(depth);
    const { decision, action } = opponentAction(line, opponentSeat);
    const counts = this.opponents.get(identity(opponentId, 'valid opponent ID'))?.depths.get(depth)?.get(decision);
    if (counts) return { depth, decision, action, taken: counts.taken[action], opportunities: counts.opportunities };
  }
}
