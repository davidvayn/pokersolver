import { cardToStr, comboKey, parseBoard, rangeComboCount, type Range } from '@/lib/cards';
import { adaptedDeepFlop } from '@/lib/preflop/adaptive-deep';
import { deepFlop } from '@/lib/preflop/deep';
import { DEEP_BET_SIZES, DEEP_SUPPORT_OPTIONS, type DeepSetupInput, type DeepSetupResult } from './deep-setup-model';
import { cardsForCombo } from './live-ranges';
import { stratifyRange } from './stratified';
import { initialRiverDraft, riverGame, type RiverDraft } from './study';

export type { DeepSetupInput, DeepSetupMetadata, DeepSetupResult, DeepSupport } from './deep-setup-model';

function exactCards(text: string, count: number, description: string): number[] {
  const cards = parseBoard(text);
  if (cards.length !== count || new Set(cards).size !== count) throw new Error(`Enter ${count} distinct cards for ${description}.`);
  return cards;
}

function decimalWeight(weight: number): string {
  const [digits, exponent] = String(weight).split('e-');
  return exponent === undefined ? digits : `0.${'0'.repeat(Number(exponent) - 1)}${digits.replace('.', '')}`;
}

function exactRangeText(range: Range): string {
  return [...range].sort(([a], [b]) => a - b).map(([key, weight]) => {
    const label = cardsForCombo(key).map(cardToStr).join('');
    return weight === 1 ? label : `${label}:${decimalWeight(weight)}`;
  }).join(',');
}

function compatibleKey(range: Range, cards: number[]): number | undefined {
  for (const key of range.keys()) if (cardsForCombo(key).every(card => !cards.includes(card))) return key;
}

function retainedWeight(source: Range, selected: Range): number {
  const included = [...selected.keys()].reduce((sum, key) => sum + (source.get(key) ?? 0), 0);
  return Math.min(1, included / rangeComboCount(source));
}

export function buildDeepSetup(input: DeepSetupInput): DeepSetupResult {
  const { depth, line, support, seed, opponent } = input;
  if (!DEEP_SUPPORT_OPTIONS.includes(support)) throw new Error('Choose a supported combo limit.');
  if (!Number.isInteger(seed) || seed < 0 || seed > 0xffff_ffff) throw new Error('Enter a whole-number seed from 0 to 4294967295.');
  if (opponent && input.hero && input.hero.seat === opponent.seat) throw new Error('The opponent and exact hero combo must use different seats.');
  const board = exactCards(input.board, 3, 'the flop');
  const adapted = opponent && adaptedDeepFlop(depth, line, opponent.seat, opponent.evidence);
  const { ranges, potBb, stackBb } = adapted ?? deepFlop(depth, line);
  const unblocked = (range: Range): Range => new Map([...range].filter(([key, weight]) => weight > 0 && cardsForCombo(key).every(card => !board.includes(card))));
  const available: [Range, Range] = [unblocked(ranges[0]), unblocked(ranges[1])];
  if (available.some(range => !range.size)) throw new Error('Both ranges need positive weight after removing flop blockers.');

  let hero: DeepSetupResult['hero'];
  if (input.hero) {
    const { seat, cards } = input.hero;
    if (seat !== 0 && seat !== 1) throw new Error('Choose OOP (BB) or IP (BTN) for the exact combo.');
    const [first, second] = exactCards(cards, 2, 'the exact combo');
    const key = comboKey(first, second);
    if (board.includes(first) || board.includes(second)) throw new Error('The flop blocks the exact combo.');
    if (!available[seat].has(key)) throw new Error(`The exact combo has no weight in the ${seat === 0 ? 'OOP (BB)' : 'IP (BTN)'} range for this preflop line.`);
    hero = { seat, comboKey: key };
  }

  const select = (seat: 0 | 1, requiredKey?: number): Range => support === 'full'
    ? available[seat]
    : stratifyRange(available[seat], board, support, seat === 0 ? seed : (seed ^ 0x9e37_79b9) >>> 0, requiredKey);
  const selected: [Range, Range] = [select(0, hero?.seat === 0 ? hero.comboKey : undefined), select(1, hero?.seat === 1 ? hero.comboKey : undefined)];
  if (hero) {
    const other = hero.seat === 0 ? 1 : 0;
    const cards = cardsForCombo(hero.comboKey);
    if (compatibleKey(selected[other], cards) === undefined) {
      const opposite = compatibleKey(available[other], cards);
      if (opposite === undefined) throw new Error('The exact combo has no compatible opponent holding in this preflop line.');
      selected[other] = select(other, opposite);
    }
  } else if (![...selected[0].keys()].some(key => compatibleKey(selected[1], cardsForCombo(key)) !== undefined)) {
    throw new Error('The selected ranges have no compatible private deal. Try a larger combo limit or another seed.');
  }

  const draft: RiverDraft = {
    ...initialRiverDraft, board, pot: String(potBb), oopStack: String(stackBb), ipStack: String(stackBb),
    oopRange: exactRangeText(selected[0]), ipRange: exactRangeText(selected[1]),
    flopOopBet: DEEP_BET_SIZES.flop, flopIpBet: DEEP_BET_SIZES.flop, flopOopRaise: '', flopIpRaise: '',
    turnOopBet: DEEP_BET_SIZES.turn, turnIpBet: DEEP_BET_SIZES.turn, turnOopRaise: '', turnIpRaise: '',
    oopBet: DEEP_BET_SIZES.river, ipBet: DEEP_BET_SIZES.river, oopRaise: '', ipRaise: '',
    maxRaises: '0', allIn: true,
  };
  return {
    draft,
    game: riverGame(draft),
    metadata: {
      depth, line, board, support, seed, potBb, stackBb,
      availableCombos: [available[0].size, available[1].size],
      usedCombos: [selected[0].size, selected[1].size],
      retainedWeightFraction: [retainedWeight(available[0], selected[0]), retainedWeight(available[1], selected[1])],
      ...(opponent && adapted ? { adjustment: { ...adapted.adjustment, seat: opponent.seat, evidence: opponent.evidence } } : {}),
    },
    ...(hero ? { hero } : {}),
  };
}
