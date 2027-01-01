import { comboKey, comboLabelToCombos } from '@/lib/cards';
import { deepFlop, deepPolicy } from './deep';
import type { DeepDepth, DeepLine } from './deep';
import { opponentAction } from './adaptive-deep-model';
import type { DeepOpponentAdjustment, DeepOpponentRead, DeepOpponentSeat } from './adaptive-deep-model';

export { opponentAction } from './adaptive-deep-model';
export type {
  DeepOpponentAdjustment, DeepOpponentEvidence, DeepOpponentProfile, DeepOpponentRead, DeepOpponentSeat,
} from './adaptive-deep-model';

const MIN_OPPORTUNITIES = 50;
const MIN_WIDENING = 0.03;
const MAX_WIDENING = 0.10;
const ONE_SIDED_95_Z = 1.6448536269514722;

function wilsonLower(taken: number, opportunities: number): number {
  const rate = taken / opportunities;
  const z = ONE_SIDED_95_Z;
  const scale = z * z / opportunities;
  return Math.max(0, (rate + scale / 2 - z * Math.sqrt((rate * (1 - rate) + scale / 4) / opportunities)) / (1 + scale));
}

export function adaptedDeepFlop(
  depth: DeepDepth, line: DeepLine, opponent: DeepOpponentSeat, read?: DeepOpponentRead,
): ReturnType<typeof deepFlop> & { adjustment: DeepOpponentAdjustment } {
  const flop = deepFlop(depth, line);
  const { decision, action } = opponentAction(line, opponent);
  const { chart, dealMass, actionLossBb } = deepPolicy(depth, decision);
  const index = chart.actions.indexOf(action);
  const baselineRate = chart.summary[index];
  const baseline = (reason: string, evidenceLowerBound: number | null = null) => ({
    ...flop,
    adjustment: { status: 'baseline' as const, reason, baselineRate, appliedRate: baselineRate, evidenceLowerBound },
  });

  let evidenceLowerBound: number | null = null;
  let increase: number;
  let reason: string;
  if (!read) return baseline('The baseline range applies with no observations for this action.');
  if ('profile' in read) {
    if (read.profile === 'lag') {
      increase = action === 'raise' ? 0.10 : 0.05;
      reason = `The loose-aggressive preset assumes an action rate up to ${100 * increase} percentage points higher.`;
    } else if (read.profile === 'loosePassive') {
      if (action === 'raise' && decision !== 'open') return baseline('The loose-passive preset uses the baseline re-raise rate.');
      increase = action === 'call' ? 0.10 : 0.05;
      reason = `The loose-passive preset assumes an action rate up to ${100 * increase} percentage points higher.`;
    } else {
      throw new Error('Choose a supported opponent preset.');
    }
  } else {
    if (read.depth !== depth || read.decision !== decision || read.action !== action) {
      throw new Error('Opponent observations must match the stack depth, decision, and action.');
    }
    const { taken, opportunities } = read;
    if (!Number.isSafeInteger(opportunities) || opportunities < 0 || !Number.isSafeInteger(taken) || taken < 0 || taken > opportunities) {
      throw new Error('Enter whole-number observation counts with actions between zero and the opportunity count.');
    }
    if (opportunities < MIN_OPPORTUNITIES) return baseline(`Range widening requires at least ${MIN_OPPORTUNITIES} opportunities for this action.`);

    evidenceLowerBound = wilsonLower(taken, opportunities);
    increase = Math.min(MAX_WIDENING, evidenceLowerBound - baselineRate);
    if (increase < MIN_WIDENING) {
      return baseline('The 95% lower bound must be at least 3 percentage points above the baseline.', evidenceLowerBound);
    }
    reason = 'The observed action rate supports adding the eligible hands with the lowest modeled action loss first.';
  }
  if (!actionLossBb) return baseline('This strategy supplies baseline ranges only.', evidenceLowerBound);

  const targetRate = Math.min(1, baselineRate + increase);
  const candidates = Object.keys(dealMass).filter(label => dealMass[label] > 0 && chart.frequencies[label][index] < 1)
    .sort((a, b) => actionLossBb[a][index] - actionLossBb[b][index] || (a < b ? -1 : a > b ? 1 : 0));

  // The chart's deal mass is measured immediately before this action. For a
  // raise, the other player's later call affects their flop range only.
  let appliedRate = baselineRate;
  const range = flop.ranges[opponent];
  for (const label of candidates) {
    const remaining = targetRate - appliedRate;
    if (remaining <= 0) break;
    const before = chart.frequencies[label][index];
    const capacity = dealMass[label] * (1 - before);
    const after = remaining < capacity ? before + remaining / dealMass[label] : 1;
    if (after <= before) break;
    for (const [a, b] of comboLabelToCombos(label)) range.set(comboKey(a, b), chart.reach[label] * after);
    appliedRate += dealMass[label] * (after - before);
    if (remaining <= capacity) break;
  }
  if (appliedRate === baselineRate) return baseline('This action already reaches every eligible hand.', evidenceLowerBound);

  return {
    ...flop,
    adjustment: {
      status: 'wider', reason, baselineRate, appliedRate, evidenceLowerBound,
    },
  };
}
