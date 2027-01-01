import { comboKey, parseBoard, type Range } from '@/lib/cards';
import { adaptedDeepFlop } from '@/lib/preflop/adaptive-deep';
import { deepFlop } from '@/lib/preflop/deep';
import { assertFullDeepSetup, DEEP_BET_SIZES, exactDeepRangeText, type DeepSetupInput, type DeepSetupResult } from './deep-setup-model';
import { cardsForCombo } from './live-ranges';
import { initialRiverDraft, riverGame, type RiverDraft } from './study';

export type { DeepSetupInput, DeepSetupMetadata, DeepSetupResult } from './deep-setup-model';

function exactCards(text: string, count: number, description: string): number[] {
  const cards = parseBoard(text);
  if (cards.length !== count || new Set(cards).size !== count) throw new Error(`Enter ${count} distinct cards for ${description}.`);
  return cards;
}

function hasCompatibleCombo(range: Range, cards: number[]): boolean {
  for (const key of range.keys()) if (cardsForCombo(key).every(card => !cards.includes(card))) return true;
  return false;
}

export function buildDeepSetup(input: DeepSetupInput): DeepSetupResult {
  assertFullDeepSetup(input);
  const { depth, line, opponent } = input;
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
    if (!hasCompatibleCombo(available[seat === 0 ? 1 : 0], [first, second])) {
      throw new Error('The exact combo has no compatible opponent holding in this preflop line.');
    }
    hero = { seat, comboKey: key };
  } else if (![...available[0].keys()].some(key => hasCompatibleCombo(available[1], cardsForCombo(key)))) {
    throw new Error('The preflop ranges have no compatible private deal on this flop.');
  }

  const draft: RiverDraft = {
    ...initialRiverDraft, board, pot: String(potBb), oopStack: String(stackBb), ipStack: String(stackBb),
    oopRange: exactDeepRangeText(available[0]), ipRange: exactDeepRangeText(available[1]),
    flopOopBet: DEEP_BET_SIZES.flop, flopIpBet: DEEP_BET_SIZES.flop, flopOopRaise: '', flopIpRaise: '',
    turnOopBet: DEEP_BET_SIZES.turn, turnIpBet: DEEP_BET_SIZES.turn, turnOopRaise: '', turnIpRaise: '',
    oopBet: DEEP_BET_SIZES.river, ipBet: DEEP_BET_SIZES.river, oopRaise: '', ipRaise: '',
    maxRaises: '0', allIn: true,
  };
  const game = riverGame(draft);
  for (const [seat, range] of game.ranges.entries()) {
    if (range.length !== available[seat].size || range.some(({ comboKey, weight }) => available[seat].get(comboKey) !== weight)) {
      throw new Error('The prepared game must preserve every available combo and its original weight.');
    }
  }
  return {
    draft,
    game,
    metadata: {
      depth, line, board, potBb, stackBb,
      availableCombos: [available[0].size, available[1].size],
      usedCombos: [game.ranges[0].length, game.ranges[1].length],
      ...(opponent && adapted ? { adjustment: { ...adapted.adjustment, seat: opponent.seat, evidence: opponent.evidence } } : {}),
    },
    ...(hero ? { hero } : {}),
  };
}
