import { cardToStr, comboKey, comboLabelToCombos, handClassLabel } from '@/lib/cards';
import type { DeepOpponentAdjustment, DeepOpponentRead } from '@/lib/preflop/adaptive-deep-model';
import type { DeepDepth, DeepLine } from '@/lib/preflop/deep';
import type { LiveSeat } from './live-types';
import type { RiverDraft } from './study';
import type { PostflopGameSpec } from './types';

export { opponentAction as observedAction } from '@/lib/preflop/adaptive-deep-model';

export const DEEP_LINE_LABELS: Record<DeepLine, string> = {
  single: 'Single-raised pot',
  threeBet: '3-bet pot',
  fourBet: '4-bet pot',
  fiveBet: '5-bet pot',
};

export const DEEP_BET_SIZES = { flop: '33%', turn: '50%', river: '75%' } as const;

export interface DeepSetupInput {
  depth: DeepDepth;
  line: DeepLine;
  board: string;
  hero?: { seat: LiveSeat; cards: string };
  opponent?: { seat: LiveSeat; evidence: DeepOpponentRead };
}

export interface DeepSetupMetadata {
  depth: DeepDepth;
  line: DeepLine;
  board: number[];
  potBb: number;
  stackBb: number;
  availableCombos: [number, number];
  usedCombos: [number, number];
  adjustment?: DeepOpponentAdjustment & { seat: LiveSeat; evidence: DeepOpponentRead };
}

export interface DeepSetupResult {
  draft: RiverDraft;
  game: PostflopGameSpec;
  metadata: DeepSetupMetadata;
  hero?: { seat: LiveSeat; comboKey: number };
}

export function hasLegacyDeepSampling(request: object): boolean {
  return 'support' in request || 'seed' in request;
}

export function assertFullDeepSetup(input: DeepSetupInput): void {
  if (typeof input !== 'object' || input === null) throw new Error('Invalid preflop setup.');
  if (hasLegacyDeepSampling(input)) throw new Error('Refresh the preflop setup to use every weighted combo.');
}

function decimalWeight(weight: number): string {
  // The editor accepts decimal notation and needs the exact round-trip weight.
  const [digits, exponent] = String(weight).split('e-');
  return exponent === undefined ? digits : `0.${'0'.repeat(Number(exponent) - 1)}${digits.replace('.', '')}`;
}

const HAND_CLASSES = Array.from({ length: 169 }, (_, index) => {
  const label = handClassLabel(Math.floor(index / 13), index % 13);
  return { label, combos: comboLabelToCombos(label).map(([a, b]) => ({
    key: comboKey(a, b), label: cardToStr(a) + cardToStr(b),
  })) };
});

function weightedLabel(label: string, weight: number): string {
  return weight === 1 ? label : `${label}:${decimalWeight(weight)}`;
}

export function exactDeepRangeText(range: ReadonlyMap<number, number>): string {
  const tokens: string[] = [];
  for (const { label, combos } of HAND_CLASSES) {
    const first = range.get(combos[0].key);
    if (first !== undefined && combos.every(({ key }) => range.get(key) === first)) {
      tokens.push(weightedLabel(label, first));
    } else {
      for (const combo of combos) {
        const weight = range.get(combo.key);
        if (weight !== undefined) tokens.push(weightedLabel(combo.label, weight));
      }
    }
  }
  return tokens.join(',');
}
