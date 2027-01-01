import { cardToStr, comboKey, comboLabelToCombos, handClassLabel } from '@/lib/cards';
import type { DeepOpponentAdjustment, DeepOpponentRead } from '@/lib/preflop/adaptive-deep-model';
import type { DeepDepth, DeepLine } from '@/lib/preflop/deep';
import { buildFullRangeExpansion } from './full-range-expansion';
import type { LiveSeat } from './live-types';
import { initialRiverDraft, riverGame, type RiverDraft } from './study';
import type { CoreSize, PostflopGameSpec } from './types';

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
  expanded?: boolean;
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
  expanded?: boolean;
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
  if (input.expanded !== undefined && typeof input.expanded !== 'boolean') throw new Error('Invalid preflop betting mode.');
}

function gridText(sizes: CoreSize[], unitsPerBb: number): string {
  return sizes.map(size => size.kind === 'pot' ? `${size.basisPoints / 100}%` : `${size.chips / unitsPerBb}bb`).join(',');
}

type DeepDraftRoot = Pick<RiverDraft, 'board' | 'pot' | 'oopStack' | 'ipStack' | 'oopRange' | 'ipRange'>;

export function prepareDeepDraftGame(root: DeepDraftRoot, expanded?: boolean): Pick<DeepSetupResult, 'draft' | 'game'> {
  const draft: RiverDraft = {
    ...initialRiverDraft, ...root,
    flopOopBet: DEEP_BET_SIZES.flop, flopIpBet: DEEP_BET_SIZES.flop, flopOopRaise: '', flopIpRaise: '',
    turnOopBet: DEEP_BET_SIZES.turn, turnIpBet: DEEP_BET_SIZES.turn, turnOopRaise: '', turnIpRaise: '',
    oopBet: DEEP_BET_SIZES.river, ipBet: DEEP_BET_SIZES.river, oopRaise: '', ipRaise: '',
    maxRaises: '0', allIn: true,
  };
  const base = riverGame(draft);
  if (expanded !== true) return { draft, game: base };

  const { game } = buildFullRangeExpansion(base);
  const { maxRaises, minBet, includeAllIn, streets: [flop, turn, river] } = game.betting;
  const text = (grid: CoreSize[]) => gridText(grid, game.unitsPerBb);
  return {
    game,
    draft: {
      ...draft,
      flopOopBet: text(flop.bets[0]), flopIpBet: text(flop.bets[1]),
      flopOopRaise: text(flop.raises[0]), flopIpRaise: text(flop.raises[1]),
      turnOopBet: text(turn.bets[0]), turnIpBet: text(turn.bets[1]),
      turnOopRaise: text(turn.raises[0]), turnIpRaise: text(turn.raises[1]),
      oopBet: text(river.bets[0]), ipBet: text(river.bets[1]),
      oopRaise: text(river.raises[0]), ipRaise: text(river.raises[1]),
      maxRaises: maxRaises === null ? '' : String(maxRaises), minBet: String(minBet / game.unitsPerBb), allIn: includeAllIn,
    },
  };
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
