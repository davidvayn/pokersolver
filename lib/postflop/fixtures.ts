/** Prespecified benchmark expansion only; not a strategy or an app-side solver. */
import benchmark from '@/data/postflop/benchmark-v1.json';
import { comboKey, comboLabelToCombos } from '@/lib/cards';
import type { CoreSize, CoreStreetGrid, PostflopGameSpec } from './types';

interface Profile { kind: string; classes?: string[]; suitWeights?: number[] }
interface Case {
  id: string; board: number[]; potBb: number; stacksBb: number[];
  streetBetsBb?: number[]; rangeProfiles: string[]; regularBetBps: number[];
  raiseBps: number[]; maxRaises: number; includeAllIn: boolean; initialActor: number;
}
export function benchmarkGame(id: string): PostflopGameSpec {
  const c = (benchmark.cases as Case[]).find((entry) => entry.id === id);
  if (!c) throw new Error('Unknown frozen postflop benchmark ID');
  const profiles = benchmark.profiles as Record<string, Profile>;
  const ranges = c.rangeProfiles.map((name) => {
    const p = profiles[name];
    if (!p) throw new Error('Unknown range profile');
    const combos: Array<[number, number]> = [];
    if (p.kind === 'all-combos') {
      for (let high = 1; high < 52; high++) for (let low = 0; low < high; low++) combos.push([high, low]);
    } else {
      if (!p.classes?.length) throw new Error('Range profile requires declared classes');
      for (const label of p.classes) combos.push(...comboLabelToCombos(label));
    }
    const rows = new Map<number, number>();
    for (const [a, b] of combos) {
      if (c.board.includes(a) || c.board.includes(b)) continue;
      const weight = p.kind === 'suit-weighted' ? p.suitWeights![a & 3] * p.suitWeights![b & 3] : 1;
      rows.set(comboKey(a, b), weight);
    }
    return [...rows].sort(([a], [b]) => a - b).map(([comboKey, weight]) => ({ comboKey, weight }));
  }) as PostflopGameSpec['ranges'];
  const sized = (values: number[]): CoreSize[] => values.map((basisPoints) => ({ kind: 'pot', basisPoints }));
  const grid = (): CoreStreetGrid => ({ bets: [sized(c.regularBetBps), sized(c.regularBetBps)], raises: [sized(c.raiseBps), sized(c.raiseBps)] });
  const bets = (c.streetBetsBb ?? [0, 0]).map((v) => v * 1000) as [number, number];
  return {
    schemaVersion: 1, unitsPerBb: 1000, board: [...c.board], potBeforeStreet: c.potBb * 1000,
    stacks: c.stacksBb.map((v) => v * 1000) as [number, number], streetBets: bets,
    toAct: c.initialActor as 0 | 1, acted: [bets[0] > 0, bets[1] > 0],
    lastFullRaise: Math.max(1000, ...bets), raises: 0, ranges,
    betting: { minBet: 1000, maxRaises: c.maxRaises, includeAllIn: c.includeAllIn, streets: [grid(), grid(), grid()] },
    payoff: { kind: 'rake-free' },
  };
}
