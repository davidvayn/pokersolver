import chart100 from '@/data/preflop/deep-100.json';
import chart200 from '@/data/preflop/deep-200.json';
import { cardRank, cardSuit, comboKey, parseBoard, RANKS } from '@/lib/cards';
import type { DeepDecision, DeepLine } from '@/lib/preflop/deep';
import type { DeepSetupInput, DeepSetupResult } from './deep-setup-model';
import { isKey, requireData, validateSnapshot, validateView } from './protocol';
import type { CoreInspection, PostflopGameSpec, RiverOptions, RiverSnapshot, RiverView } from './types';

type PreparedGame = Pick<DeepSetupResult, 'game' | 'metadata' | 'hero'>;
type Seat = 0 | 1;
type Action = 'raise' | 'call';
type ClassWeights = Readonly<Record<string, number>>;
type RangeRow = PostflopGameSpec['ranges'][0][number];
interface ChartNode {
  actor: number;
  actions: readonly string[];
  raiseToBb?: number;
  frequencies: Readonly<Record<string, readonly number[]>>;
  actionLossBb: Readonly<Record<string, readonly number[]>>;
}

const DECISIONS = ['open', 'vsOpen', 'vsThreeBet', 'vsFourBet', 'vsFiveBet'] as const;
const CALL_AT: Record<DeepLine, Exclude<typeof DECISIONS[number], 'open'>> = {
  single: 'vsOpen', threeBet: 'vsThreeBet', fourBet: 'vsFourBet', fiveBet: 'vsFiveBet',
};
const SEATS = [0, 1] as const;
const CHIPS_PER_BB = 1000;
const STANDARD_TARGET = 0.005;
const ROUNDING_TOLERANCE = 1e-10;

// Enumerate concrete cards independently of the class-to-combo expansion in
// the importer. Array indices are the canonical triangular combo keys.
const DECK = Array.from({ length: 52 }, (_, high) =>
  Array.from({ length: high }, (_, low) => {
    const ranks = RANKS[cardRank(high)] + RANKS[cardRank(low)];
    const label = ranks[0] === ranks[1] ? ranks : ranks + (cardSuit(high) === cardSuit(low) ? 's' : 'o');
    return { high, low, label };
  }),
).flat();

function disjoint(a: typeof DECK[number], b: typeof DECK[number]) {
  return a.high !== b.high && a.high !== b.low && a.low !== b.high && a.low !== b.low;
}

function close(actual: number, expected: number) {
  return Number.isFinite(actual) && Math.abs(actual - expected) <= ROUNDING_TOLERANCE * Math.abs(expected);
}

function sameList<T>(a: readonly T[], b: readonly T[]) {
  return a.length === b.length && b.every((value, i) => a[i] === value);
}

function boardCards(text: string, count: number) {
  const cards = parseBoard(text);
  requireData(cards.length === count && new Set(cards).size === count, 'full-range input cards');
  return cards;
}

function sameRead(a: NonNullable<DeepSetupInput['opponent']>['evidence'], b: typeof a) {
  if ('profile' in a) return 'profile' in b && a.profile === b.profile;
  return !('profile' in b) && a.depth === b.depth && a.decision === b.decision && a.action === b.action &&
    a.taken === b.taken && a.opportunities === b.opportunities;
}

/** Before the opponent action, sum only disjoint deals over exact cards. */
function classDealMass(own: ClassWeights, other: ClassWeights) {
  const mass: Record<string, number> = {};
  for (const a of DECK) {
    if (!own[a.label]) continue;
    let compatible = 0;
    for (const b of DECK) if (disjoint(a, b)) compatible += other[b.label];
    mass[a.label] = (mass[a.label] ?? 0) + own[a.label] * compatible;
  }
  const total = Object.values(mass).reduce((sum, weight) => sum + weight, 0);
  requireData(total > 0, 'full-range opponent action reach');
  for (const label of Object.keys(mass)) mass[label] /= total;
  return mass;
}

function widenedFrequencies(
  input: DeepSetupInput, decision: DeepDecision, action: Action, node: ChartNode,
  frequencies: ClassWeights, own: ClassWeights, other: ClassWeights,
) {
  const evidence = input.opponent!.evidence;
  const mass = classDealMass(own, other);
  const baselineRate = Object.entries(mass).reduce((sum, [label, weight]) => sum + weight * frequencies[label], 0);
  let evidenceLowerBound: number | null = null;
  let increase: number;
  if ('profile' in evidence) {
    requireData(evidence.profile === 'lag' || evidence.profile === 'loosePassive', 'full-range opponent profile');
    increase = evidence.profile === 'lag' ? (action === 'raise' ? 0.10 : 0.05)
      : action === 'call' ? 0.10 : decision === 'open' ? 0.05 : 0;
  } else {
    const { opportunities, taken } = evidence;
    requireData(evidence.depth === input.depth && evidence.decision === decision && evidence.action === action &&
      Number.isSafeInteger(taken) && Number.isSafeInteger(opportunities) && taken >= 0 && opportunities >= taken,
    'full-range opponent observations');
    if (opportunities >= 50) {
      const z = 1.6448536269514722;
      evidenceLowerBound = (taken + z ** 2 / 2 - z * Math.sqrt(taken * (1 - taken / opportunities) + z ** 2 / 4)) /
        (opportunities + z ** 2);
      evidenceLowerBound = Math.max(0, evidenceLowerBound);
    }
    const supported = (evidenceLowerBound ?? baselineRate) - baselineRate;
    increase = supported >= 0.03 ? Math.min(0.10, supported) : 0;
  }

  const adjusted = { ...frequencies };
  const losses = node.actionLossBb;
  const index = node.actions.indexOf(action);
  const candidates = Object.keys(mass).filter(label => mass[label] > 0 && frequencies[label] < 1).sort()
    .sort((a, b) => losses[a][index] - losses[b][index]);
  let remaining = Math.min(increase, Math.max(0, 1 - baselineRate));
  let added = 0;
  for (const label of candidates) {
    if (remaining <= 0) break;
    const moved = Math.min(remaining, mass[label] * (1 - frequencies[label]));
    adjusted[label] = moved < remaining ? 1 : Math.min(1, frequencies[label] + moved / mass[label]);
    remaining -= moved;
    added += moved;
  }
  return { frequencies: adjusted, baselineRate, appliedRate: baselineRate + added, evidenceLowerBound, widened: added > 0 };
}

function chartReaches(input: DeepSetupInput, metadata: PreparedGame['metadata']) {
  requireData((input.depth === 100 || input.depth === 200) && Object.hasOwn(CALL_AT, input.line), 'full-range depth or line');
  const nodes: Record<DeepDecision, ChartNode> = (input.depth === 100 ? chart100 : chart200).nodes;
  const terminal = DECISIONS.indexOf(CALL_AT[input.line]);
  const line = DECISIONS.slice(0, terminal + 1);
  const commitments = nodes[line[terminal - 1]].raiseToBb!;
  const prior = Object.fromEntries(Object.keys(nodes.open.frequencies).map(label => [label, 1]));
  const reaches: [ClassWeights, ClassWeights] = [prior, prior];
  const { adjustment } = metadata;
  const opponent = input.opponent;
  requireData(opponent ? adjustment && adjustment.seat === opponent.seat && sameRead(adjustment.evidence, opponent.evidence)
    : adjustment === undefined, 'full-range opponent read');
  if (opponent) requireData(SEATS.includes(opponent.seat) && opponent.seat !== input.hero?.seat, 'full-range opponent seat');
  const observed = opponent && line.findLast(decision => nodes[decision].actor === 1 - opponent.seat);
  let widenedSeat: Seat | undefined;

  for (const decision of line) {
    const node = nodes[decision];
    const seat = (1 - node.actor) as Seat;
    const action = decision === CALL_AT[input.line] ? 'call' : 'raise';
    const actionIndex = node.actions.indexOf(action);
    let frequencies = Object.fromEntries(Object.entries(node.frequencies).map(([label, row]) => [label, row[actionIndex]]));
    if (decision === observed) {
      const expected = widenedFrequencies(input, decision, action, node, frequencies, reaches[seat], reaches[1 - seat]);
      requireData(adjustment!.status === (expected.widened ? 'wider' : 'baseline') &&
        close(adjustment!.baselineRate, expected.baselineRate) && close(adjustment!.appliedRate, expected.appliedRate) &&
        (expected.evidenceLowerBound === null ? adjustment!.evidenceLowerBound === null
          : close(adjustment!.evidenceLowerBound!, expected.evidenceLowerBound)), 'full-range opponent adjustment');
      frequencies = expected.frequencies;
      if (expected.widened) widenedSeat = seat;
    }
    reaches[seat] = Object.fromEntries(Object.entries(reaches[seat]).map(([label, weight]) => [label, weight * frequencies[label]]));
  }
  return { reaches, potBb: 2 * commitments, stackBb: input.depth - commitments, widenedSeat };
}

function verifyRows(rows: readonly RangeRow[], expected: readonly RangeRow[], detail: string, exact = false) {
  requireData(rows.length === expected.length, `${detail} combo count`);
  const byKey = new Map(rows.map(row => [row.comboKey, row.weight]));
  requireData(byKey.size === rows.length, `${detail} duplicate combo`);
  for (const { comboKey, weight } of expected) {
    const actual = byKey.get(comboKey);
    requireData(actual !== undefined && (exact ? actual === weight : close(actual, weight)), `${detail} combo ${comboKey} weight`);
  }
}

function verifyRoot(game: PostflopGameSpec, board: number[], potBb: number, stackBb: number) {
  const { betting } = game;
  requireData(game.schemaVersion === 1 && game.unitsPerBb === CHIPS_PER_BB && sameList(game.board, board) &&
    game.potBeforeStreet === potBb * CHIPS_PER_BB && sameList(game.stacks, [stackBb * CHIPS_PER_BB, stackBb * CHIPS_PER_BB]) &&
    game.toAct === 0 && sameList(game.streetBets, [0, 0]) && sameList(game.acted, [false, false]) &&
    game.lastFullRaise === CHIPS_PER_BB && game.raises === 0 && game.payoff.kind === 'rake-free', 'full-range game root');
  requireData(betting.minBet === CHIPS_PER_BB && betting.maxRaises === 0 && betting.includeAllIn === true &&
    betting.streets.length === 3, 'full-range betting model');
  [3300, 5000, 7500].forEach((basisPoints, street) => {
    const grid = betting.streets[street];
    requireData(grid.bets.length === 2 && grid.raises.length === 2 && SEATS.every(seat => {
      const [size] = grid.bets[seat];
      return grid.bets[seat].length === 1 && size.kind === 'pot' && size.basisPoints === basisPoints && grid.raises[seat].length === 0;
    }), 'full-range betting grid');
  });
}

/** Check the actual builder/worker reply against the bundled preflop chart actions. */
export function verifyFullRangeSetup(input: DeepSetupInput, prepared: PreparedGame) {
  const { game, metadata, hero } = prepared;
  requireData(!('support' in input || 'seed' in input || 'support' in metadata || 'seed' in metadata), 'legacy sampled setup');
  const board = boardCards(input.board, 3);
  const { reaches, potBb, stackBb, widenedSeat } = chartReaches(input, metadata);
  verifyRoot(game, board, potBb, stackBb);
  requireData(metadata.depth === input.depth && metadata.line === input.line && sameList(metadata.board, board) &&
    metadata.potBb === potBb && metadata.stackBb === stackBb, 'full-range setup metadata');
  const unblocked = (seat: Seat) => DECK.flatMap(({ high, low, label }, comboKey) => {
    const weight = reaches[seat][label];
    return weight > 0 && !board.includes(high) && !board.includes(low) ? [{ comboKey, weight }] : [];
  });
  const ranges = [unblocked(0), unblocked(1)] as const;
  const comboCounts = [ranges[0].length, ranges[1].length] as const;
  requireData(game.ranges.length === 2 && sameList(metadata.usedCombos, comboCounts) &&
    sameList(metadata.availableCombos, comboCounts), 'full-range reported support');
  for (const seat of SEATS) verifyRows(game.ranges[seat], ranges[seat], `full-range seat ${seat}`, seat !== widenedSeat);

  const totalWeight = ranges.map(range => range.reduce((sum, row) => sum + row.weight, 0));
  requireData(totalWeight.every(weight => weight > 0), 'full-range empty support');
  const priors = ranges.map((range, seat) => range.map(row => ({ ...row, weight: row.weight / totalWeight[seat] })));
  const oopJoint = priors[0].map(row => {
    const compatible = priors[1].reduce((mass, other) => mass +
      (disjoint(DECK[row.comboKey], DECK[other.comboKey]) ? other.weight : 0), 0);
    return { ...row, weight: row.weight * compatible };
  });
  const compatibleMass = oopJoint.reduce((sum, row) => sum + row.weight, 0);
  requireData(compatibleMass > 0, 'full-range compatible deal support');
  if (input.hero) {
    const { seat, cards } = input.hero;
    const key = comboKey(...boardCards(cards, 2) as [number, number]);
    requireData(SEATS.includes(seat) && hero?.seat === seat && hero.comboKey === key &&
      ranges[seat].some(row => row.comboKey === key) && ranges[1 - seat].some(row => disjoint(DECK[key], DECK[row.comboKey])),
    'full-range exact hero combo');
  } else requireData(hero === undefined, 'full-range unexpected exact hero combo');
  return { comboCounts, totalWeight, compatibleMass, priors,
    rootPosterior: oopJoint.map(row => ({ ...row, weight: row.weight / compatibleMass })) };
}

/** Verify a browser receipt with a portable-core inspection of its actual game input. */
export function verifyFullRangeQualification(
  input: DeepSetupInput, prepared: PreparedGame, options: RiverOptions, snapshot: RiverSnapshot,
  inspection: CoreInspection, rootView: RiverView,
) {
  const evidence = verifyFullRangeSetup(input, prepared);
  const { game, metadata } = prepared;
  const canonicalBoard = [...game.board].sort((a, b) => a - b);
  verifyRoot(inspection.canonicalGame, canonicalBoard, metadata.potBb, metadata.stackBb);
  requireData(inspection.canonicalGame.ranges.length === 2, 'full-range core seat count');
  for (const seat of SEATS) verifyRows(inspection.canonicalGame.ranges[seat], evidence.priors[seat], `full-range core seat ${seat}`);
  requireData(isKey(inspection.gameKey) && snapshot.gameKey === inspection.gameKey &&
    inspection.startingPot === game.potBeforeStreet && close(inspection.compatibleMass, evidence.compatibleMass),
  'full-range core game identity or mass');
  validateSnapshot(snapshot, game, options, true);
  const q = snapshot.quality;
  const target = q.startingPotBb * options.targetPotFraction;
  const gains = SEATS.map(seat => Math.max(0, q.bestResponseValueBb[seat] - q.profileValueBb[seat]));
  requireData(options.targetPotFraction > 0 && options.targetPotFraction <= STANDARD_TARGET &&
    q.requestedTargetBb === target && q.nashConvBb <= target && q.attainedPotFraction <= STANDARD_TARGET &&
    sameList(q.responseGainBb, gains) && q.nashConvBb === gains[0] + gains[1] &&
    q.attainedPotFraction === q.nashConvBb / q.startingPotBb &&
    q.conservationResidualBb === Math.abs(q.profileValueBb[0] + q.profileValueBb[1] - q.startingPotBb),
  'full-range qualification target or measured residual');

  validateView(rootView, game, snapshot, []);
  const { state } = rootView;
  requireData(state.phase === 'decision' && state.toAct === game.toAct && state.potBeforeStreet === game.potBeforeStreet &&
    sameList(state.stacks, game.stacks) && sameList(state.streetBets, game.streetBets) && sameList(state.acted, game.acted) &&
    state.raises === game.raises && state.lastFullRaise === game.lastFullRaise && !rootView.zeroReach && close(rootView.reachProbability, 1) &&
    rootView.actions.length === inspection.actions.length && rootView.actions.every((action, index) => {
      const expected = inspection.actions[index];
      return action.id === expected.id && action.kind === expected.kind && action.target === expected.target && action.allIn === expected.allIn;
    }), 'full-range root view');
  verifyRows(rootView.rows.map(({ comboKey, posteriorWeight }) => ({ comboKey, weight: posteriorWeight })),
    evidence.rootPosterior, 'full-range root posterior');
  const rootValue = rootView.rows.reduce((value, row) => value + row.posteriorWeight * (row.policyEvBb ?? 0), 0);
  requireData(Math.abs(rootValue - q.profileValueBb[0]) <= 1e-8 * (1 + q.startingPotBb), 'full-range root profile value');
  const rootResidual = Math.max(...rootView.rows.map(row => Math.abs(1 - row.probabilities.reduce((sum, p) => sum + p, 0))));
  requireData(rootResidual <= q.probabilityResidual + 4 * Number.EPSILON, 'full-range root probability residual');
  return evidence;
}
