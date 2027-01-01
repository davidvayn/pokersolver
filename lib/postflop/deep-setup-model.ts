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

export const DEEP_SUPPORT_OPTIONS = [32, 64, 128, 256, 'full'] as const;
export type DeepSupport = typeof DEEP_SUPPORT_OPTIONS[number];

export const DEEP_BET_SIZES = { flop: '33%', turn: '50%', river: '75%' } as const;

export interface DeepSetupInput {
  depth: DeepDepth;
  line: DeepLine;
  board: string;
  support: DeepSupport;
  seed: number;
  hero?: { seat: LiveSeat; cards: string };
  opponent?: { seat: LiveSeat; evidence: DeepOpponentRead };
}

export interface DeepSetupMetadata {
  depth: DeepDepth;
  line: DeepLine;
  board: number[];
  support: DeepSupport;
  seed: number;
  potBb: number;
  stackBb: number;
  availableCombos: [number, number];
  usedCombos: [number, number];
  retainedWeightFraction: [number, number];
  adjustment?: DeepOpponentAdjustment & { seat: LiveSeat; evidence: DeepOpponentRead };
}

export interface DeepSetupResult {
  draft: RiverDraft;
  game: PostflopGameSpec;
  metadata: DeepSetupMetadata;
  hero?: { seat: LiveSeat; comboKey: number };
}
