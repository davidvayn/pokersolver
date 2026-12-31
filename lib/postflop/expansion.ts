import type { CoreSize, CoreStreetGrid, ExpandedAudit, PostflopGameSpec, RiverTrial } from './types';

export interface ExpansionSize {
  actor: 0 | 1;
  kind: 'bet' | 'raise';
  basisPoints: number;
}

export interface ExpansionAction extends ExpansionSize {
  path: string[];
  actionId: string;
  target: number;
}

export interface ExpansionOpportunity extends ExpansionAction {
  gainBb: number;
}

type IneligibleExpansion = 'no-legal-candidates' | 'no-material-gain' | 'grid-full';
export type ExpansionRecommendation =
  | { size: ExpansionSize; opportunity: ExpansionOpportunity; reason: null }
  | { size: null; opportunity: null; reason: IneligibleExpansion | 'trials-unavailable' | 'no-improvement' };

const BET_FRACTIONS = [500, 1000, 5000, 15_000];
const RAISE_FRACTIONS = [5000, 10_000];
const CORE_GRID_CAP = 16;
const RIVER_TRIAL_LIMIT = 4;
export const EDITOR_GRID_CAP = 3;
export const MAX_EXPANSION_ACTIONS = 2 * BET_FRACTIONS.length + 2 * (CORE_GRID_CAP + 1) * RAISE_FRACTIONS.length;

type Position = Pick<PostflopGameSpec, 'stacks' | 'streetBets' | 'toAct' | 'acted' | 'lastFullRaise' | 'raises'>;
type BettingRules = PostflopGameSpec['betting'];
interface Decision { path: string[]; position: Position }
interface ExpandedGame {
  game: PostflopGameSpec;
  additions: ExpansionSize[];
  actions: ExpansionAction[];
}
interface WagerGeometry {
  kind: ExpansionSize['kind'];
  actor: ExpansionSize['actor'];
  high: number;
  cap: number;
  minimum: number;
  base: number;
}

function gridSizes(grid: CoreStreetGrid, { actor, kind }: Pick<ExpansionSize, 'actor' | 'kind'>): CoreSize[] {
  return (kind === 'bet' ? grid.bets : grid.raises)[actor];
}

function wagerGeometry(game: PostflopGameSpec, pos: Position): WagerGeometry | null {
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
function wagerTarget(size: CoreSize, { high, cap, minimum, base }: WagerGeometry): number | null {
  const raw = size.kind === 'to' ? BigInt(size.chips)
    : BigInt(high) + (BigInt(base) * BigInt(size.basisPoints) + 5000n) / 10_000n;
  const target = raw >= BigInt(cap) ? cap : Number(raw);
  return target > high && (target - high >= minimum || target === cap) ? target : null;
}

function configuredTargets(grid: CoreStreetGrid, geometry: WagerGeometry, { includeAllIn }: BettingRules): Set<number> {
  const targets = new Set<number>();
  for (const size of gridSizes(grid, geometry)) {
    const target = wagerTarget(size, geometry);
    if (target !== null) targets.add(target);
  }
  if (includeAllIn) targets.add(geometry.cap);
  return targets;
}

function openingDecisions(game: PostflopGameSpec): Decision[] {
  const root = { path: [], position: game };
  if (Math.max(...game.streetBets) > 0 || game.acted[1 - game.toAct]) return [root];
  const acted: Position['acted'] = [...game.acted];
  acted[game.toAct] = true;
  return [root, { path: ['check'], position: { ...game, acted, toAct: game.toAct === 0 ? 1 : 0 } }];
}

function wagerResponses(game: PostflopGameSpec, grid: CoreStreetGrid, decisions: Decision[]): Decision[] {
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

function sameSize(a: ExpansionSize, b: ExpansionSize): boolean {
  return a.actor === b.actor && a.kind === b.kind && a.basisPoints === b.basisPoints;
}

function appendSizes(game: PostflopGameSpec, grid: CoreStreetGrid, decisions: Decision[], additions: ExpansionSize[], selected?: readonly ExpansionSize[]) {
  const geometries = decisions.map(({ position }) => wagerGeometry(game, position));
  for (const kind of ['bet', 'raise'] as const) {
    for (const actor of [0, 1] as const) {
      const sizes = gridSizes(grid, { actor, kind });
      const nodes = geometries.flatMap(geometry => geometry?.kind === kind && geometry.actor === actor
        ? [{ geometry, covered: configuredTargets(grid, geometry, game.betting) }] : []);
      if (!nodes.length) continue;
      for (const basisPoints of kind === 'bet' ? BET_FRACTIONS : RAISE_FRACTIONS) {
        if (sizes.length >= CORE_GRID_CAP) break;
        const size = { actor, kind, basisPoints };
        if (selected && !selected.some(entry => sameSize(size, entry))) continue;
        const potSize = { kind: 'pot', basisPoints } as const;
        const newTargets = nodes.flatMap(({ geometry, covered }) => {
          const target = wagerTarget(potSize, geometry);
          return target !== null && !covered.has(target) ? [{ target, geometry, covered }] : [];
        });
        // A clipped percentage can otherwise add an implicit effective shove
        // when the configured menu provides no all-in at that decision.
        if (!newTargets.length || newTargets.some(({ target, geometry }) => target === geometry.cap)) continue;
        sizes.push(potSize);
        additions.push(size);
        for (const { target, covered } of newTargets) covered.add(target);
      }
    }
  }
}

/** Grow only the starting-street grids, preserving the configured actions and
 * limits. Wider opening grids also shape the raise candidates so a previously
 * selected size can be compared against the same diagnostic tree. Report new
 * legal actions only at the input tree's root and first response decisions. */
export function buildExpandedGame(game: PostflopGameSpec, selected?: readonly ExpansionSize[]): ExpandedGame {
  const street = game.board.length - 3;
  const original = game.betting.streets[street];
  const additions: ExpansionSize[] = [];
  const actions: ExpansionAction[] = [];
  if (!original || selected?.length === 0) return { game, additions, actions };
  const grid: CoreStreetGrid = { bets: [[...original.bets[0]], [...original.bets[1]]],
    raises: [[...original.raises[0]], [...original.raises[1]]] };
  const opening = openingDecisions(game);
  appendSizes(game, grid, opening, additions, selected);
  appendSizes(game, grid, wagerResponses(game, grid, opening), additions, selected);
  if (!additions.length) return { game, additions, actions };

  for (const { path, position } of [...opening, ...wagerResponses(game, original, opening)]) {
    const geometry = wagerGeometry(game, position);
    if (!geometry) continue;
    const covered = configuredTargets(original, geometry, game.betting);
    for (const size of additions) {
      if (size.actor !== geometry.actor || size.kind !== geometry.kind) continue;
      const target = wagerTarget({ kind: 'pot', basisPoints: size.basisPoints }, geometry);
      if (target === null || covered.has(target)) continue;
      covered.add(target);
      actions.push({ ...size, path, actionId: `wager:${target}`, target });
    }
  }
  for (const gridName of ['bets', 'raises'] as const) {
    for (const actor of [0, 1] as const) {
      const sizes = grid[gridName][actor];
      if (sizes.length === original[gridName][actor].length) continue;
      // Match the portable core's order so successive revisions yield the same
      // expanded spec independent of which diagnostic size was added first.
      sizes.sort((a, b) => a.kind === 'pot' ? b.kind === 'pot' ? a.basisPoints - b.basisPoints : -1
        : b.kind === 'to' ? a.chips - b.chips : 1);
    }
  }
  const streets: BettingRules['streets'] = [...game.betting.streets];
  streets[street] = grid;
  return { game: { ...game, betting: { ...game.betting, streets } }, additions, actions };
}

function checkedExpansionBatch(game: PostflopGameSpec, sizes: readonly ExpansionSize[], reference: ExpandedGame): PostflopGameSpec | null {
  if (!sizes.length) return game;
  const street = game.board.length - 3;
  const grid = game.betting.streets[street];
  if (!grid || sizes.some(size => !reference.additions.some(available => sameSize(size, available)))) return null;
  for (const actor of [0, 1] as const) {
    for (const kind of ['bet', 'raise'] as const) {
      const count = sizes.filter(size => size.actor === actor && size.kind === kind).length;
      if (count > 0 && gridSizes(grid, { actor, kind }).length + count > EDITOR_GRID_CAP) return null;
    }
  }
  const revised = buildExpandedGame(game, sizes);
  if (revised.additions.length !== sizes.length) return null;
  const rebuiltReference = buildExpandedGame(revised.game).game.betting.streets[street];
  return JSON.stringify(rebuiltReference) === JSON.stringify(reference.game.betting.streets[street]) ? revised.game : null;
}

/** Check the editor bound and whether the exact reference sizes can be applied. */
export function referenceExpansionFits(game: PostflopGameSpec, sizes: readonly ExpansionSize[]): boolean {
  return checkedExpansionBatch(game, sizes, buildExpandedGame(game)) !== null;
}

/** Apply a verified set atomically so a trial can be re-created with the same grid. */
export function applyExpansionBatch(game: PostflopGameSpec, sizes: readonly ExpansionSize[]): PostflopGameSpec {
  const revised = checkedExpansionBatch(game, sizes, buildExpandedGame(game));
  if (!revised) throw new Error('Audited sizes no longer fit the configured grid or expanded reference');
  return revised;
}

function rankOpportunities(game: PostflopGameSpec, opportunities: readonly ExpansionOpportunity[]): ExpansionOpportunity[] | IneligibleExpansion {
  const grid = game.betting.streets[game.board.length - 3];
  if (!grid || !opportunities.length) return 'no-legal-candidates';
  const startingPotBb = (game.potBeforeStreet + game.streetBets[0] + game.streetBets[1]) / game.unitsPerBb;
  const material = opportunities.filter(entry => Number.isFinite(entry.gainBb) && entry.gainBb > startingPotBb * 1e-9);
  if (!material.length) return 'no-material-gain';
  const eligible = material.filter(entry => gridSizes(grid, entry).length < EDITOR_GRID_CAP);
  if (!eligible.length) return 'grid-full';
  return eligible.sort((a, b) => b.gainBb - a.gainBb || a.actor - b.actor || Number(a.kind === 'raise') - Number(b.kind === 'raise')
    || a.basisPoints - b.basisPoints || a.path.length - b.path.length
    || (a.path.join('/') < b.path.join('/') ? -1 : a.path.join('/') > b.path.join('/') ? 1 : 0));
}

function matchOpportunities(actions: readonly ExpansionAction[], candidates: ExpandedAudit['candidates']): ExpansionOpportunity[] {
  return actions.flatMap(action => {
    const candidate = candidates.find(row => row.actor === action.actor && row.actionId === action.actionId
      && row.wagerTargetChips === action.target && row.path.length === action.path.length
      && row.path.every((event, index) => event === action.path[index]));
    return candidate ? [{ ...action, gainBb: candidate.gainBb }] : [];
  });
}

function topSizes(ranked: ExpansionOpportunity[]): ExpansionOpportunity[] {
  const shortlist: ExpansionOpportunity[] = [];
  for (const opportunity of ranked) {
    if (shortlist.some(entry => sameSize(entry, opportunity))) continue;
    shortlist.push(opportunity);
    if (shortlist.length === RIVER_TRIAL_LIMIT) break;
  }
  return shortlist;
}

function recommendedSize(opportunity: ExpansionOpportunity): ExpansionRecommendation {
  const { actor, kind, basisPoints } = opportunity;
  return { size: { actor, kind, basisPoints }, opportunity, reason: null };
}

/** Choose a single material, audited deviation with room in the editor.
 * Opportunity gains are in starting-pot-weighted bb from the expanded audit. */
export function recommendExpansion(game: PostflopGameSpec, opportunities: readonly ExpansionOpportunity[]): ExpansionRecommendation {
  const ranked = rankOpportunities(game, opportunities);
  return typeof ranked === 'string' ? { size: null, opportunity: null, reason: ranked } : recommendedSize(ranked[0]);
}

/** Each starting-street grid size needs only one trial, even when several
 * audited decisions use it. Rank the size by its strongest material gain. */
export function expansionShortlist(game: PostflopGameSpec, candidates: ExpandedAudit['candidates']): ExpansionOpportunity[] {
  const ranked = rankOpportunities(game, matchOpportunities(buildExpandedGame(game).actions, candidates));
  return typeof ranked === 'string' ? [] : topSizes(ranked);
}

/** Test balanced menus so a new bet is accompanied by credible responses and
 * both seats can adapt. The per-slot set also tests asymmetry indicated by the
 * audit. Every set still has to qualify against the actual expanded reference. */
export function jointRiverShortlist(game: PostflopGameSpec, candidates: ExpandedAudit['candidates']): ExpansionSize[][] {
  if (game.board.length !== 5) return [];
  const reference = buildExpandedGame(game);
  const ranked = rankOpportunities(game, matchOpportunities(reference.actions, candidates));
  if (typeof ranked === 'string') return [];

  const symmetric = (bets: number[], raises: number[]) => reference.additions.filter(size =>
    (size.kind === 'bet' ? bets : raises).includes(size.basisPoints));
  const strongestPerSlot: ExpansionSize[] = [];
  for (const { actor, kind, basisPoints } of ranked) {
    if (strongestPerSlot.some(size => size.actor === actor && size.kind === kind)) continue;
    strongestPerSlot.push({ actor, kind, basisPoints });
  }
  const proposals = [symmetric([5000, 15_000], [5000]), symmetric([5000], [5000, 10_000]),
    symmetric([5000], [5000]), strongestPerSlot];
  const shortlist: ExpansionSize[][] = [];
  for (const sizes of proposals) {
    if (sizes.length < 2 || sizes.length === reference.additions.length
      || shortlist.some(previous => previous.length === sizes.length && previous.every(size => sizes.some(other => sameSize(size, other))))
      || !checkedExpansionBatch(game, sizes, reference)) continue;
    shortlist.push(sizes);
  }
  return shortlist;
}

/** River trials use a shared frozen reference and can disqualify a size that
 * gained EV as a deviation but weakened the re-solved policy. */
export function selectExpansion(game: PostflopGameSpec, audit: ExpandedAudit, riverTrials?: readonly RiverTrial[]): ExpansionRecommendation {
  const opportunities = matchOpportunities(buildExpandedGame(game).actions, audit.candidates);
  if (riverTrials === undefined) return recommendExpansion(game, opportunities);
  const ranked = rankOpportunities(game, opportunities);
  if (typeof ranked === 'string') return { size: null, opportunity: null, reason: ranked };
  const comparable = topSizes(ranked).flatMap(opportunity => riverTrials
    .filter(({ size, snapshot, audit: checked }) => sameSize(size, opportunity) && snapshot.quality.qualified
      && checked.baseGameKey === snapshot.gameKey && checked.baseStrategyKey === snapshot.strategyKey
      && checked.expandedGameKey === audit.expandedGameKey && checked.expandedStrategyKey === audit.expandedStrategyKey
      && checked.startingPotBb === audit.startingPotBb
      && Number.isFinite(checked.expandedNashConvBb) && checked.expandedNashConvBb >= 0)
    .map(trial => ({ opportunity, nashConvBb: trial.audit.expandedNashConvBb })));
  if (!comparable.length) return { size: null, opportunity: null, reason: 'trials-unavailable' };
  comparable.sort((a, b) => a.nashConvBb - b.nashConvBb);
  const best = comparable[0];
  return best.nashConvBb < audit.expandedNashConvBb
    ? recommendedSize(best.opportunity) : { size: null, opportunity: null, reason: 'no-improvement' };
}
