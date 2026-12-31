import type { ExpansionSize } from './expansion';
import type { CoreSize, CoreStreetGrid, PostflopGameSpec } from './types';

type Position = Pick<PostflopGameSpec, 'stacks' | 'streetBets' | 'toAct' | 'acted' | 'lastFullRaise' | 'raises'>;
export type BettingRules = PostflopGameSpec['betting'];
export interface Decision { path: string[]; position: Position }
export interface WagerGeometry {
  kind: ExpansionSize['kind'];
  actor: ExpansionSize['actor'];
  high: number;
  cap: number;
  minimum: number;
  base: number;
}

export function gridSizes(grid: CoreStreetGrid, { actor, kind }: Pick<ExpansionSize, 'actor' | 'kind'>): CoreSize[] {
  return (kind === 'bet' ? grid.bets : grid.raises)[actor];
}

export function wagerGeometry(game: PostflopGameSpec, pos: Position): WagerGeometry | null {
  const { streetBets, stacks, toAct: actor, acted, lastFullRaise, raises } = pos;
  const opponent = actor === 0 ? 1 : 0;
  const high = Math.max(...streetBets);
  const cap = Math.min(streetBets[0] + stacks[0], streetBets[1] + stacks[1]);
  const { minBet, maxRaises } = game.betting;
  if (cap <= high || stacks[opponent] === 0 || acted[actor]
    || high > 0 && maxRaises !== null && raises >= maxRaises) return null;
  const call = high - streetBets[actor];
  return { kind: high === 0 ? 'bet' : 'raise', actor, high, cap,
    minimum: high === 0 ? minBet : lastFullRaise,
    base: game.potBeforeStreet + streetBets[0] + streetBets[1] + call };
}

// Mirror the portable core's integer-chip rounding for this bounded enumeration.
// Products can exceed Number.MAX_SAFE_INTEGER even for a valid table total.
export function wagerTarget(size: CoreSize, { high, cap, minimum, base }: WagerGeometry): number | null {
  const raw = size.kind === 'to' ? BigInt(size.chips)
    : BigInt(high) + (BigInt(base) * BigInt(size.basisPoints) + 5000n) / 10_000n;
  const target = raw >= BigInt(cap) ? cap : Number(raw);
  return target > high && (target - high >= minimum || target === cap) ? target : null;
}

export function configuredTargets(grid: CoreStreetGrid, geometry: WagerGeometry, { includeAllIn }: BettingRules): Set<number> {
  const targets = new Set<number>();
  for (const size of gridSizes(grid, geometry)) {
    const target = wagerTarget(size, geometry);
    if (target !== null) targets.add(target);
  }
  if (includeAllIn) targets.add(geometry.cap);
  return targets;
}

export function openingDecisions(game: PostflopGameSpec): Decision[] {
  const root = { path: [], position: game };
  if (Math.max(...game.streetBets) > 0 || game.acted[1 - game.toAct]) return [root];
  const acted: Position['acted'] = [...game.acted];
  acted[game.toAct] = true;
  return [root, { path: ['check'], position: { ...game, acted, toAct: game.toAct === 0 ? 1 : 0 } }];
}

export function wagerResponses(game: PostflopGameSpec, grid: CoreStreetGrid, decisions: Decision[]): Decision[] {
  const responses: Decision[] = [];
  for (const { path, position } of decisions) {
    const geometry = wagerGeometry(game, position);
    if (!geometry) continue;
    const { actor, high, minimum } = geometry;
    const raises = position.raises + (high > 0 ? 1 : 0);
    if (raises > 65_535) continue;
    for (const target of [...configuredTargets(grid, geometry, game.betting)].sort((a, b) => a - b)) {
      const opponent = actor === 0 ? 1 : 0;
      const stacks: Position['stacks'] = [...position.stacks];
      const streetBets: Position['streetBets'] = [...position.streetBets];
      const acted: Position['acted'] = [...position.acted];
      const full = target - high >= minimum;
      stacks[actor] -= target - streetBets[actor];
      streetBets[actor] = target;
      acted[actor] = true;
      if (full) acted[opponent] = false;
      responses.push({ path: [...path, `wager:${target}`], position: { stacks, streetBets, toAct: opponent, acted,
        lastFullRaise: full ? target - high : position.lastFullRaise, raises } });
    }
  }
  return responses;
}

// Dense enough to distinguish common small bets and raises while spanning
// overbets. Candidate percentages are screened before any solver allocation.
const POT_FRACTIONS = [
  500, 750, 1000, 1250, 1500, 1750, 2000, 2500, 3000, 3333,
  3750, 4000, 4500, 5000, 5500, 6000, 6667, 7500, 8000, 9000,
  10_000, 11_000, 12_500, 15_000, 17_500, 20_000, 25_000, 30_000, 40_000,
] as const;
export const ADAPTIVE_GRID_CAP = 3;

type SizingReason = 'opening-bet' | 'overbet' | 'small-bet' | 'first-raise' | 'larger-raise' | 'size-gap';
interface SizingNode { geometry: WagerGeometry; covered: Set<number> }
interface SizingPreference { fraction: number; reason: SizingReason }
interface SizingChoice {
  size: ExpansionSize;
  reason: SizingReason;
  newActions: number;
}
interface Candidate extends SizingChoice {
  targets: (number | null)[];
  score: number;
}
export interface AdaptiveSizingSelection {
  additions: ExpansionSize[];
  choices: SizingChoice[];
  /** Fractions tested across reachable seat and wager-kind menus. */
  screenedCandidates: number;
  /** Candidates with distinct legal effects after clipping, rounding and deduplication. */
  legalCandidates: number;
  /** New actions at the opening and first-response decisions, including new openings. */
  selectedActions: number;
}

function sizeGap(ordinary: number[], lower: number, upper: number): number {
  if (lower >= upper) return lower;
  const bounds = [lower, ...ordinary.filter(size => size > lower && size < upper), upper].sort((a, b) => a - b);
  let widest = 0;
  let midpoint = lower;
  for (let i = 1; i < bounds.length; i++) {
    const width = bounds[i] / bounds[i - 1];
    if (width <= widest) continue;
    widest = width;
    midpoint = Math.sqrt(bounds[i] * bounds[i - 1]);
  }
  return midpoint;
}

function sizingPreference({ geometry, covered }: SizingNode): SizingPreference {
  const { kind, base, high, cap, minimum } = geometry;
  const effectiveFraction = (cap - high) / base;
  const ordinary = [...covered].filter(target => target < cap).map(target => (target - high) / base);
  const floor = minimum / base;
  const preferredHalfStack = (fraction: number) => Math.max(floor, Math.min(fraction, effectiveFraction / 2));

  if (kind === 'bet') {
    if (!ordinary.length) return { fraction: preferredHalfStack(0.6667), reason: 'opening-bet' };
    // Make room for a polar bet when the effective stack can accommodate it
    // and the menu currently offers only sub-pot bets or a shove.
    if (effectiveFraction >= 2.5 && Math.max(...ordinary) < 1) return { fraction: Math.max(floor, 1.5), reason: 'overbet' };
    if (Math.min(...ordinary) > 0.35) return { fraction: preferredHalfStack(0.25), reason: 'small-bet' };
  } else {
    if (!ordinary.length) return { fraction: preferredHalfStack(0.5), reason: 'first-raise' };
    if (effectiveFraction >= 2 && Math.max(...ordinary) <= 0.65) return { fraction: Math.max(floor, 1), reason: 'larger-raise' };
  }
  return { fraction: sizeGap(ordinary, Math.max(0.05, floor), Math.min(2, effectiveFraction * 0.75)), reason: 'size-gap' };
}

function evaluateCandidate(size: ExpansionSize, nodes: SizingNode[], preferences: SizingPreference[]): Candidate | null {
  let score = 0;
  let strongest = 0;
  let reason: SizingReason = 'size-gap';
  let newActions = 0;
  const targets: Candidate['targets'] = [];
  for (let i = 0; i < nodes.length; i++) {
    const { geometry, covered } = nodes[i];
    const target = wagerTarget({ kind: 'pot', basisPoints: size.basisPoints }, geometry);
    if (target === null || covered.has(target)) {
      targets.push(null);
      continue;
    }
    // Do not introduce an implicit shove when all-ins are absent here.
    if (target === geometry.cap) return null;
    targets.push(target);
    const preference = preferences[i];
    const actualFraction = (target - geometry.high) / geometry.base;
    const nominalFraction = size.basisPoints / 10_000;
    const distance = Math.abs(Math.log(actualFraction / preference.fraction));
    const quotedDistance = Math.abs(Math.log(nominalFraction / preference.fraction));
    const fit = 1 / (1 + 2 * distance + 0.01 * quotedDistance);
    score += fit;
    newActions++;
    if (fit > strongest) {
      strongest = fit;
      reason = preference.reason;
    }
  }
  return newActions ? { size, reason, newActions, targets, score } : null;
}

function rankedCandidates(slot: Pick<ExpansionSize, 'kind' | 'actor'>, nodes: SizingNode[]): Candidate[] {
  const preferences = nodes.map(sizingPreference);
  const distinct = new Map<string, Candidate>();
  for (const basisPoints of POT_FRACTIONS) {
    const candidate = evaluateCandidate({ ...slot, basisPoints }, nodes, preferences);
    if (!candidate) continue;
    const signature = candidate.targets.join(',');
    const previous = distinct.get(signature);
    if (!previous || candidate.score > previous.score) distinct.set(signature, candidate);
  }
  return [...distinct.values()].sort((a, b) => b.score - a.score || a.size.basisPoints - b.size.basisPoints);
}

/** Screen a broad candidate lattice, then reserve only one or two extra sizes
 * per seat and wager kind. Reasons describe betting geometry. A strategy's
 * value and NashConv still need the solver's separate response check. */
export function selectAdaptiveSizes(game: PostflopGameSpec, limitPerActor = 1): AdaptiveSizingSelection {
  const result: AdaptiveSizingSelection = { additions: [], choices: [], screenedCandidates: 0, legalCandidates: 0, selectedActions: 0 };
  const original = game.betting.streets[game.board.length - 3];
  if (!original) return result;
  const grid: CoreStreetGrid = { bets: [[...original.bets[0]], [...original.bets[1]]],
    raises: [[...original.raises[0]], [...original.raises[1]]] };
  const limit = Math.min(2, Math.max(0, Math.floor(limitPerActor)));
  const opening = openingDecisions(game);
  for (const kind of ['bet', 'raise'] as const) {
    const decisions = kind === 'bet' ? opening : [...opening, ...wagerResponses(game, grid, opening)];
    const geometries = decisions.map(({ position }) => wagerGeometry(game, position));
    const selected: [SizingChoice[], SizingChoice[]] = [[], []];
    for (const actor of [0, 1] as const) {
      const slot = { kind, actor };
      const nodes = geometries.flatMap(geometry => geometry?.kind === kind && geometry.actor === actor
        ? [{ geometry, covered: configuredTargets(grid, geometry, game.betting) }] : []);
      if (!nodes.length) continue;
      const sizes = gridSizes(grid, slot);
      let ranked = rankedCandidates(slot, nodes);
      result.screenedCandidates += POT_FRACTIONS.length;
      result.legalCandidates += ranked.length;
      for (let i = 0; i < limit && sizes.length < ADAPTIVE_GRID_CAP && ranked.length; i++) {
        const { size, reason, newActions, targets } = ranked[0];
        selected[actor].push({ size, reason, newActions });
        sizes.push({ kind: 'pot', basisPoints: size.basisPoints });
        targets.forEach((target, index) => {
          if (target !== null) nodes[index].covered.add(target);
        });
        result.selectedActions += newActions;
        if (i + 1 < limit && sizes.length < ADAPTIVE_GRID_CAP) ranked = rankedCandidates(slot, nodes);
      }
    }
    for (let i = 0; i < limit; i++) {
      for (const entry of selected) {
        const choice = entry[i];
        if (choice) result.choices.push(choice);
      }
    }
  }
  result.additions = result.choices.map(({ size }) => size);
  return result;
}
