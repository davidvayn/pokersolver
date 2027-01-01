import {
  configuredTargets, gridSizes, openingDecisions, selectAdaptiveSizes, wagerGeometry, wagerResponses, wagerTarget,
} from './adaptive-sizing';
import type { ExpansionAction, ExpansionSize } from './expansion';
import type { CoreStreetGrid, PostflopGameSpec } from './types';

export interface FullRangeExpansion {
  game: PostflopGameSpec;
  additions: ExpansionSize[];
  /** Distinct non-all-in actions supplied by the adaptive sizes in the final flop tree. */
  actions: ExpansionAction[];
  /** Effective all-in responses to flop bets, including newly added bets. */
  allInRaiseActions: Pick<ExpansionAction, 'actor' | 'path' | 'actionId' | 'target'>[];
  screenedCandidates: number;
  legalCandidates: number;
}

const SINGLE_RAISED_RAISE_ROW_LIMIT = 1810;

/** Extend the deep setup's fresh flop and preserve its exact private ranges. */
export function buildFullRangeExpansion(baseGame: PostflopGameSpec): FullRangeExpansion {
  const { board, streetBets, acted, raises } = baseGame;
  if (board.length !== 3 || streetBets.some(Boolean) || acted.some(Boolean) || raises !== 0) {
    throw new Error('Adaptive full-range sizing requires a fresh flop.');
  }

  const [original, turn, river] = baseGame.betting.streets;
  const grid: CoreStreetGrid = {
    bets: [[...original.bets[0]], [...original.bets[1]]],
    raises: [[...original.raises[0]], [...original.raises[1]]],
  };
  const game: PostflopGameSpec = {
    ...baseGame,
    betting: { ...baseGame.betting, maxRaises: 1, streets: [grid, turn, river] },
  };
  const singleRaised = game.unitsPerBb === 1000 && game.potBeforeStreet === 5000;
  const totalRows = game.ranges[0].length + game.ranges[1].length;
  const selection = selectAdaptiveSizes(game);
  const additions: ExpansionSize[] = [];
  const actions: ExpansionAction[] = [];
  const opening = openingDecisions(game);

  for (const kind of ['bet', 'raise'] as const) {
    const sizes = selection.additions.filter(size => size.kind === kind).map(size => (
      // In the widest single-raised games, 33.33% remains a full raise against
      // the 33% opening and leaves just the effective shove against the overbet.
      kind === 'raise' && singleRaised && totalRows > SINGLE_RAISED_RAISE_ROW_LIMIT
        ? { ...size, basisPoints: 3333 } : size
    ));
    const decisions = kind === 'bet' ? opening : wagerResponses(game, grid, opening);
    const legalActions = decisions.flatMap(({ path, position }) => {
      const geometry = wagerGeometry(game, position);
      if (geometry?.kind !== kind) return [];
      const size = sizes.find(size => size.actor === geometry.actor);
      if (!size) return [];
      const target = wagerTarget({ kind: 'pot', basisPoints: size.basisPoints }, geometry);
      if (target === null || target === geometry.cap
        || configuredTargets(grid, geometry, game.betting).has(target)) return [];
      return [{ ...size, path, actionId: `wager:${target}`, target }];
    });
    for (const size of sizes) {
      if (!legalActions.some(action => action.actor === size.actor)) continue;
      gridSizes(grid, size).push({ kind: 'pot', basisPoints: size.basisPoints });
      additions.push(size);
    }
    actions.push(...legalActions);
  }

  if (singleRaised && game.betting.includeAllIn) {
    // A fixed root effective stack clips to the effective stack on each later
    // street. This keeps the original opening shoves and limits shove raises to the flop.
    const chips = Math.min(...game.stacks);
    const shove = { kind: 'to', chips } as const;
    const withShove = (sizes: CoreStreetGrid['bets']): CoreStreetGrid['bets'] => [
      [...sizes[0], shove], [...sizes[1], shove],
    ];
    grid.bets = withShove(grid.bets);
    grid.raises = withShove(grid.raises);
    game.betting.includeAllIn = false;
    game.betting.streets = [grid, { ...turn, bets: withShove(turn.bets) }, { ...river, bets: withShove(river.bets) }];
  }

  const allInRaiseActions = wagerResponses(game, grid, opening).flatMap(({ path, position }) => {
    const geometry = wagerGeometry(game, position);
    if (geometry?.kind !== 'raise' || !configuredTargets(grid, geometry, game.betting).has(geometry.cap)) return [];
    const { actor, cap: target } = geometry;
    return [{ actor, path, actionId: `wager:${target}`, target }];
  });
  const { screenedCandidates, legalCandidates } = selection;
  return { game, additions, actions, allInRaiseActions, screenedCandidates, legalCandidates };
}
