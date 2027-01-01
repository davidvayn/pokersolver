import type { DeepDecision, DeepDepth, DeepLine } from './deep';

export type DeepOpponentSeat = 0 | 1; // 0 = BB, 1 = BTN/SB

interface ObservedAction {
  decision: DeepDecision;
  action: 'call' | 'raise';
}

export interface DeepOpponentEvidence extends ObservedAction {
  depth: DeepDepth;
  taken: number;
  opportunities: number;
}

export type DeepOpponentProfile = 'lag' | 'loosePassive';
export type DeepOpponentRead = DeepOpponentEvidence | { profile: DeepOpponentProfile };

export interface DeepOpponentAdjustment {
  status: 'baseline' | 'wider';
  reason: string;
  baselineRate: number;
  appliedRate: number;
  evidenceLowerBound: number | null;
}

const ACTIONS: Record<DeepLine, readonly [ObservedAction, ObservedAction]> = {
  single: [{ decision: 'vsOpen', action: 'call' }, { decision: 'open', action: 'raise' }],
  threeBet: [{ decision: 'vsOpen', action: 'raise' }, { decision: 'vsThreeBet', action: 'call' }],
  fourBet: [{ decision: 'vsFourBet', action: 'call' }, { decision: 'vsThreeBet', action: 'raise' }],
  fiveBet: [{ decision: 'vsFourBet', action: 'raise' }, { decision: 'vsFiveBet', action: 'call' }],
};

export function opponentAction(line: DeepLine, opponent: DeepOpponentSeat): ObservedAction {
  if ((opponent !== 0 && opponent !== 1) || typeof line !== 'string' || !Object.hasOwn(ACTIONS, line)) {
    throw new Error('Choose a supported flop line and opponent seat.');
  }
  return { ...ACTIONS[line][opponent] };
}
