import { cardRank, cardSuit, makeCard, type Combo, type Range } from '@/lib/cards';
import { evaluate, handCategory } from '@/lib/evaluator';
import { seededRandom } from '@/lib/practice-engine';
import { cardsForCombo } from './live-ranges';

const STRAIGHT_MASKS = [0b1000000001111, ...Array.from({ length: 9 }, (_, i) => 0b11111 << i)];

interface ComboRow {
  key: number;
  cards: Combo;
  weight: number;
}

interface Stratum {
  signature: string;
  rows: ComboRow[];
  mass: number;
  count: number;
}

function boardClassifier(board: number[], blocked: ReadonlySet<number>) {
  const ranks = board.reduce((mask, card) => mask | (1 << cardRank(card)), 0);
  const topRank = Math.max(...board.map(cardRank));
  const riverScore = board.length === 5 ? evaluate(board) : undefined;
  const suits = [0, 0, 0, 0];
  for (const card of board) suits[cardSuit(card)]++;

  // Track the two highest remaining cards of each potential flush suit.
  const flushBlockers = new Map<number, number>();
  for (const [suit, count] of suits.entries()) {
    if (count < (board.length === 5 ? 3 : 2)) continue;
    let found = 0;
    for (let rank = 12; rank >= 0 && found < 2; rank--) {
      const card = makeCard(rank, suit);
      if (!blocked.has(card)) flushBlockers.set(card, 1 << (2 * suit + found++));
    }
  }

  return ([high, low]: Combo): string => {
    const score = evaluate([...board, high, low]);
    const category = handCategory(score);
    const highRank = cardRank(high);
    const lowRank = cardRank(low);
    const privateRanks = (1 << highRank) | (1 << lowRank);
    const privateSuits = [cardSuit(high), cardSuit(low)];

    let strength = 1;
    if (score === riverScore) strength = 0;
    else if (category === 0) strength += Number(highRank > topRank) + Number(lowRank > topRank);
    else if (category === 1) {
      if (highRank === lowRank) strength = highRank > topRank ? 5 : 3;
      else if (highRank === topRank || lowRank === topRank) strength = 4;
      else if (privateRanks & ranks) strength = 2;
    }

    let flushDraw = 0;
    let straightDraw = 0;
    if (board.length < 5 && category < 4) {
      for (const suit of privateSuits) {
        const suitedCards = suits[suit] + 1 + Number(privateSuits[0] === privateSuits[1]);
        if (suitedCards === 4) flushDraw = 2;
        else if (suitedCards === 3 && board.length === 3) flushDraw = Math.max(flushDraw, 1);
      }
      let outs = 0;
      for (const straight of STRAIGHT_MASKS) {
        // A draw to a straight that entirely plays the board is shared by all holdings.
        if ((straight & privateRanks & ~ranks) === 0) continue;
        const missing = straight & ~(ranks | privateRanks);
        if (missing && (missing & (missing - 1)) === 0) outs |= missing;
      }
      if (outs) straightDraw = (outs & (outs - 1)) === 0 ? 1 : 2;
    }

    const blockers = (flushBlockers.get(high) ?? 0) | (flushBlockers.get(low) ?? 0);
    return `${category}${strength}${3 * flushDraw + straightDraw}${blockers.toString(16).padStart(2, '0')}`;
  };
}

function sharedPrefix(a: string, b: string): number {
  let length = 0;
  while (length < a.length && a[length] === b[length]) length++;
  return length;
}

function makeStrata(rows: ComboRow[], classify: (cards: Combo) => string, budget: number): Stratum[] {
  const bySignature = new Map<string, Stratum>();
  for (const row of rows) {
    const signature = classify(row.cards);
    let stratum = bySignature.get(signature);
    if (!stratum) {
      stratum = { signature, rows: [], mass: 0, count: 1 };
      bySignature.set(signature, stratum);
    }
    stratum.rows.push(row);
    stratum.mass += row.weight;
  }
  const strata = [...bySignature.values()].sort((a, b) => a.signature < b.signature ? -1 : 1);
  if (strata.length <= budget) return strata;

  // When the cap is tight, keep boundaries between made-hand classes first,
  // then between strength, draw and blocker subgroups in that order.
  const boundaries = strata.slice(1).map((right, index) => ({
    index: index + 1,
    depth: sharedPrefix(strata[index].signature, right.signature),
    smallerMass: Math.min(strata[index].mass, right.mass),
  })).sort((a, b) => a.depth - b.depth || b.smallerMass - a.smallerMass || a.index - b.index);
  const splitBefore = new Set(boundaries.slice(0, budget - 1).map(boundary => boundary.index));
  const merged = [strata[0]];
  for (let index = 1; index < strata.length; index++) {
    const next = strata[index];
    if (splitBefore.has(index)) merged.push(next);
    else {
      const previous = merged[merged.length - 1];
      previous.rows.push(...next.rows);
      previous.mass += next.mass;
    }
  }
  return merged;
}

function sampleStratum({ rows, count }: Stratum, random: () => number, sample: Range): void {
  if (count === rows.length) {
    for (const { key, weight } of rows) sample.set(key, weight);
    return;
  }

  // Choose inclusion probabilities proportional to weight, capped at one.
  // Heavy rows enter with certainty, leaving one common corrected weight for
  // every sampled non-certainty row (its original weight / inclusion chance).
  rows.sort((a, b) => b.weight - a.weight || a.key - b.key);
  const suffixMass = new Array<number>(rows.length + 1).fill(0);
  for (let index = rows.length - 1; index >= 0; index--) {
    suffixMass[index] = rows[index].weight + suffixMass[index + 1];
  }
  let start = 0;
  while (count > 1 && rows[start].weight >= suffixMass[start] / count) {
    const row = rows[start++];
    sample.set(row.key, row.weight);
    count--;
  }

  const correctedWeight = suffixMass[start] / count;
  // Shuffle the non-certainty rows and hit their inclusion intervals with one
  // randomly offset grid, giving a fixed-size sample without replacement.
  for (let index = rows.length - 1; index > start; index--) {
    const swap = start + Math.floor(random() * (index - start + 1));
    [rows[index], rows[swap]] = [rows[swap], rows[index]];
  }
  let crossing = random();
  let cumulative = 0;
  for (let index = start; index < rows.length && count > 0; index++) {
    const row = rows[index];
    cumulative += row.weight / correctedWeight;
    // If summing intervals rounds just below the last crossing, fill the tail.
    if (cumulative > crossing || rows.length - index === count) {
      sample.set(row.key, correctedWeight);
      crossing++;
      count--;
    }
  }
}

/** Compress positive board-legal support, preserving relative stratum masses. */
export function stratifyRange(range: Range, board: number[], limit: number, seed: number, requiredKey?: number): Range {
  if (!Number.isSafeInteger(limit) || limit < 1) throw new Error('Range sample limit must be a positive integer');
  if (!Number.isSafeInteger(seed)) throw new Error('Range sample seed must be an integer');
  const blocked = new Set(board);
  if (board.length < 3 || board.length > 5 || blocked.size !== board.length ||
      [...blocked].some(card => !Number.isInteger(card) || card < 0 || card >= 52)) {
    throw new Error('Range sampling requires three to five unique board cards');
  }

  const rows: ComboRow[] = [];
  let required: ComboRow | undefined;
  for (const [key, weight] of range) {
    const cards = cardsForCombo(key);
    if (!Number.isFinite(weight) || weight < 0 || weight > 1) throw new Error('Range weights must be between zero and one');
    if (weight === 0 || cards.some(card => blocked.has(card))) continue;
    const row = { key, cards, weight };
    if (key === requiredKey) required = row;
    else rows.push(row);
  }
  if (requiredKey !== undefined && !required) throw new Error('The required holding must have positive unblocked range weight');

  const sample: Range = new Map();
  if (required) sample.set(required.key, required.weight);
  const budget = limit - sample.size;
  if (rows.length <= budget) {
    for (const { key, weight } of rows) sample.set(key, weight);
  } else if (budget > 0) {
    rows.sort((a, b) => a.key - b.key);
    const strata = makeStrata(rows, boardClassifier(board, blocked), budget);
    for (let remaining = budget - strata.length; remaining > 0; remaining--) {
      // Allocate spare rows by mass, reserving one per stratum and capping at its support.
      let largest: Stratum | undefined;
      let priority = -1;
      for (const stratum of strata) {
        const average = stratum.mass / (stratum.count + 1);
        if (stratum.count < stratum.rows.length && average > priority) {
          largest = stratum;
          priority = average;
        }
      }
      largest!.count++;
    }
    const random = seededRandom(seed);
    for (const stratum of strata) sampleStratum(stratum, random, sample);
  }

  // The solver normalizes each seat independently. One common scale keeps
  // every exact-combo weight in the canonical range format without clipping.
  const scale = Math.max(1, ...sample.values());
  return new Map([...sample].sort(([a], [b]) => a - b).map(([key, weight]) => {
    const scaled = weight / scale;
    if (scaled === 0) throw new Error('A sampled range weight is too small to represent');
    return [key, scaled];
  }));
}
