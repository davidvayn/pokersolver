import type { Combo } from '@/lib/cards';
import type { LiveSeat, LiveWeight } from './live-types';
import type { PostflopGameSpec, RiverView } from './types';

interface Reach {
  comboKey: number;
  cards: Combo;
  logWeight: number;
}

const DECK_SIZE = 52;
const COMBO_COUNT = DECK_SIZE * (DECK_SIZE - 1) / 2;
const MIN_NORMAL = 2 ** -1022;

export function cardsForCombo(key: number): Combo {
  if (!Number.isInteger(key) || key < 0 || key >= COMBO_COUNT) throw new Error('Invalid combo key');
  const high = Math.floor((1 + Math.sqrt(1 + 8 * key)) / 2);
  return [high, key - high * (high - 1) / 2];
}

function compatible([high, low]: Combo, [otherHigh, otherLow]: Combo): boolean {
  return high !== otherHigh && high !== otherLow && low !== otherHigh && low !== otherLow;
}

export function sampleWeighted(weights: readonly number[], random: () => number): number {
  let max = 0;
  for (const weight of weights) {
    if (!Number.isFinite(weight) || weight < 0) throw new Error('Invalid sampling weight');
    max = Math.max(max, weight);
  }
  if (max === 0) throw new Error('No positive weight to sample');
  const scaled = weights.map(weight => weight / max);
  const total = scaled.reduce((sum, weight) => sum + weight, 0);
  const roll = random();
  if (!Number.isFinite(roll) || roll < 0 || roll >= 1) throw new Error('Invalid RNG value');

  let remaining = roll * total;
  let last = 0;
  for (const [index, weight] of scaled.entries()) {
    if (weight === 0) continue;
    if (remaining < weight) return index;
    remaining -= weight;
    last = index;
  }
  // The product can round up to the endpoint. Return the last positive bin.
  return last;
}

function maxLogWeight(rows: readonly Reach[]): number {
  let max = -Infinity;
  for (const row of rows) max = Math.max(max, row.logWeight);
  return max;
}

function sumAtScale(rows: readonly Reach[], logScale: number): number {
  return rows.reduce((sum, row) => sum + Math.exp(row.logWeight - logScale), 0);
}

function normalize(rows: readonly Reach[]): LiveWeight[] {
  const max = maxLogWeight(rows);
  if (max === -Infinity) return [];
  const total = sumAtScale(rows, max);
  return rows.flatMap(({ comboKey, logWeight }) => {
    const weight = Math.exp(logWeight - max) / total;
    return weight > 0 ? [{ comboKey, weight }] : [];
  });
}

function marginal(own: readonly Reach[], other: readonly Reach[]): LiveWeight[] {
  if (!own.length || !other.length) return [];
  const scale = maxLogWeight(other);
  const scaled = other.map(row => Math.exp(row.logWeight - scale));
  const joint = own.map(row => {
    let mass = 0;
    for (let index = 0; index < other.length; index++) {
      if (compatible(row.cards, other[index].cards)) mass += scaled[index];
    }
    if (mass >= MIN_NORMAL) return { ...row, logWeight: row.logWeight + scale + Math.log(mass) };

    // When the dominant hands are blocked, rescale to the compatible subset
    // before summing. Its mass may have underflowed at the full range's scale.
    const unblocked = other.filter(opponent => compatible(row.cards, opponent.cards));
    if (!unblocked.length) return { ...row, logWeight: -Infinity };
    const localScale = maxLogWeight(unblocked);
    return { ...row, logWeight: row.logWeight + localScale + Math.log(sumAtScale(unblocked, localScale)) };
  });
  return normalize(joint);
}

function drawCombo(weights: readonly LiveWeight[], random: () => number): number {
  if (!weights.length) throw new Error('No compatible private deal on this line');
  return weights[sampleWeighted(weights.map(row => row.weight), random)].comboKey;
}

/** Public-line beliefs factor into two private reaches and exact card compatibility. */
export class LiveRanges {
  private readonly board: Set<number>;
  private readonly reaches: [Reach[], Reach[]];

  constructor(game: PostflopGameSpec) {
    this.board = new Set(game.board);
    const rootReach = (range: readonly LiveWeight[]): Reach[] => {
      const seen = new Set<number>();
      return range.flatMap(({ comboKey, weight }) => {
        const cards = cardsForCombo(comboKey);
        if (seen.has(comboKey) || !Number.isFinite(weight) || weight < 0) throw new Error('Invalid live range');
        seen.add(comboKey);
        if (weight === 0 || cards.some(card => this.board.has(card))) return [];
        return [{ comboKey, cards, logWeight: Math.log(weight) }];
      }).sort((a, b) => a.comboKey - b.comboKey);
    };
    this.reaches = [rootReach(game.ranges[0]), rootReach(game.ranges[1])];
  }

  observe(view: RiverView, actionId: string): void {
    const seat = view.state.toAct;
    const index = view.actions.findIndex(action => action.id === actionId);
    if (view.state.phase !== 'decision' || seat === null || index < 0) throw new Error('Invalid live action');
    const { board } = view.state;
    if (board.length !== this.board.size || board.some(card => !this.board.has(card))) {
      throw new Error('Live action does not match the public board');
    }
    const frequencies = new Map(view.rows.map(row => [row.comboKey, row.probabilities[index]]));
    const updated = this.reaches[seat].flatMap(row => {
      const frequency = frequencies.get(row.comboKey);
      if (frequency === undefined || !Number.isFinite(frequency) || frequency < 0 || frequency > 1) {
        throw new Error('Missing or invalid live action frequency');
      }
      return frequency > 0 ? [{ ...row, logWeight: row.logWeight + Math.log(frequency) }] : [];
    });
    // Each seat's common scale cancels in both conditional and joint ranges.
    const max = maxLogWeight(updated);
    for (const row of updated) row.logWeight -= max;
    this.reaches[seat] = updated;
  }

  dealCard(card: number): void {
    if (!Number.isInteger(card) || card < 0 || card >= DECK_SIZE || this.board.has(card)) {
      throw new Error('Invalid public card');
    }
    this.board.add(card);
    this.reaches[0] = this.reaches[0].filter(row => !row.cards.includes(card));
    this.reaches[1] = this.reaches[1].filter(row => !row.cards.includes(card));
  }

  sample(random: () => number, hero?: LiveSeat, heroKey?: number): [number, number] {
    if (heroKey !== undefined) {
      if (hero === undefined) throw new Error('A seat is required for a selected hand');
      const opponents = this.opponentRange(hero, heroKey);
      if (!opponents.length || !this.reaches[hero].some(row => row.comboKey === heroKey)) {
        throw new Error('Selected combo has no compatible reach on this line');
      }
      const opponentKey = drawCombo(opponents, random);
      return hero === 0 ? [heroKey, opponentKey] : [opponentKey, heroKey];
    }
    const oop = drawCombo(marginal(this.reaches[0], this.reaches[1]), random);
    return [oop, drawCombo(this.opponentRange(0, oop), random)];
  }

  publicRanges(): [LiveWeight[], LiveWeight[]] {
    const [oop, ip] = this.reaches;
    return [marginal(oop, ip), marginal(ip, oop)];
  }

  opponentRange(hero: LiveSeat, heroKey: number): LiveWeight[] {
    const cards = cardsForCombo(heroKey);
    if (cards.some(card => this.board.has(card))) return [];
    return normalize(this.reaches[hero === 0 ? 1 : 0].filter(row => compatible(cards, row.cards)));
  }
}
