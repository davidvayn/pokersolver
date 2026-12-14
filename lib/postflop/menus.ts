import type { CoreSize, CoreStreetGrid, PostflopGameSpec } from './types';

export type BettingMenu = 'original' | 'wide' | 'root' | 'raise';
export const RIVER_MENU_REASON = 'River-only games use Custom to preserve their decision tree.';

export const BETTING_MENUS = [
  { value: 'original', label: 'Custom', description: 'Use the configured sizes and rules on every street.' },
  { value: 'wide', label: 'Full starting street', description: 'Keep both seats’ starting street. Use a 75% bet and optional all-in on later streets.' },
  { value: 'root', label: 'Opening sizes only', description: 'Keep the first actor’s opening sizes. Use a 75% bet after a check and on later streets, with only optional all-in raises.' },
  { value: 'raise', label: 'Opening sizes + pot raise', description: 'Keep the first actor’s opening sizes. Use a 75% bet after a check and on later streets. Allow one pot-sized or optional all-in raise on the starting street.' },
] as const satisfies ReadonlyArray<{ value: BettingMenu; label: string; description: string }>;

const potSize = (basisPoints: number): CoreSize => ({ kind: 'pot', basisPoints });

function laterStreet(): CoreStreetGrid {
  return { bets: [[potSize(7500)], [potSize(7500)]], raises: [[], []] };
}

function sameSizes(a: CoreSize[], b: CoreSize[]): boolean {
  return a.length === b.length && a.every(size => b.some(other => size.kind === 'pot'
    ? other.kind === 'pot' && size.basisPoints === other.basisPoints
    : other.kind === 'to' && size.chips === other.chips));
}

/** Compare root menus structurally. Where we cannot establish that the same
 * responses will be available, keep Custom. The core generates all legal
 * wager targets, handles chip rounding and deduplicates effective caps. */
export function prepareBettingMenu(game: PostflopGameSpec, menu: BettingMenu): { game: PostflopGameSpec; reason?: string } {
  if (menu === 'original') return { game };
  const startingStreet = game.board.length - 3;
  if (startingStreet === 2) return { game, reason: RIVER_MENU_REASON };
  if (startingStreet !== 0 && startingStreet !== 1) return { game, reason: 'Complete the starting board to choose a smaller menu.' };
  const { betting, raises, streetBets, stacks, acted, toAct } = game;
  const opponent = toAct === 0 ? 1 : 0;
  const high = streetBets[opponent];
  const facing = high > streetBets[toAct];
  const effectiveCap = Math.min(streetBets[toAct] + stacks[toAct], high + stacks[opponent]);
  if (facing && effectiveCap - high < game.lastFullRaise) {
    return { game, reason: 'Custom preserves the current responses when stacks only allow a short raise or call.' };
  }
  const streets: PostflopGameSpec['betting']['streets'] = [...betting.streets];
  for (let i = startingStreet + 1; i < streets.length; ++i) streets[i] = laterStreet();
  if (menu === 'wide') return { game: { ...game, betting: { ...betting, streets } } };

  const maxRaises = Math.min(betting.maxRaises ?? 1, 1);
  if (raises > maxRaises) {
    return { game, reason: `Custom preserves the ${raises} raises already made on this street.` };
  }
  const original = betting.streets[startingStreet];
  const start = laterStreet();
  start.bets[toAct] = original.bets[toAct];
  if (menu === 'raise') start.raises = [[potSize(10_000)], [potSize(10_000)]];
  if (facing && !acted[toAct]) {
    const oldRaises = betting.maxRaises !== null && raises >= betting.maxRaises ? [] : original.raises[toAct];
    const newRaises = raises >= maxRaises ? [] : start.raises[toAct];
    const oldAllIn = betting.includeAllIn && (betting.maxRaises === null || raises < betting.maxRaises);
    const newAllIn = betting.includeAllIn && raises < maxRaises;
    if (oldAllIn !== newAllIn || !sameSizes(oldRaises, newRaises)) {
      return { game, reason: 'Custom preserves the current facing-bet responses. This menu changes the available raise settings.' };
    }
  }
  streets[startingStreet] = start;
  return { game: { ...game, betting: { ...betting, maxRaises, streets } } };
}

export function applyBettingMenu(game: PostflopGameSpec, menu: BettingMenu): PostflopGameSpec {
  return prepareBettingMenu(game, menu).game;
}
