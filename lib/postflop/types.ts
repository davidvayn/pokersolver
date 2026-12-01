/** v1 portable-core seam. Chips are nonnegative safe integers, never bb floats. */
export type ChipCount = number;
export type CoreSize = { kind: 'pot'; basisPoints: number } | { kind: 'to'; chips: ChipCount };
export interface CoreStreetGrid { bets: [CoreSize[], CoreSize[]]; raises: [CoreSize[], CoreSize[]] }
export interface PostflopGameSpec {
  schemaVersion: 1;
  unitsPerBb: number;
  board: number[];
  potBeforeStreet: ChipCount;
  stacks: [ChipCount, ChipCount];
  streetBets: [ChipCount, ChipCount];
  toAct: 0 | 1;
  acted: [boolean, boolean];
  lastFullRaise: ChipCount;
  raises: number;
  ranges: [Array<{ comboKey: number; weight: number }>, Array<{ comboKey: number; weight: number }>];
  betting: { minBet: ChipCount; maxRaises: number | null; includeAllIn: boolean; streets: [CoreStreetGrid, CoreStreetGrid, CoreStreetGrid] };
  payoff: { kind: 'rake-free' };
}
export type CoreEvent = { kind: 'action'; id: string } | { kind: 'card'; card: number };
export interface CoreRequest {
  schemaVersion: 1;
  op: 'inspect' | 'replay';
  game: PostflopGameSpec;
  events?: CoreEvent[];
  showdown?: [[number, number], [number, number]] | null;
}
export interface CoreAction { id: string; kind: 'fold' | 'check' | 'call' | 'bet' | 'raise'; target: ChipCount | null; allIn: boolean }
export interface CoreState {
  board: number[]; potBeforeStreet: ChipCount; stacks: [ChipCount, ChipCount];
  streetBets: [ChipCount, ChipCount]; toAct: 0 | 1 | null; acted: [boolean, boolean];
  lastFullRaise: ChipCount; raises: number; phase: 'decision' | 'chance' | 'fold' | 'showdown'; winner: 0 | 1 | null;
}
export interface CoreInspection {
  gameKey: string; nodeKey: string; canonicalGame: PostflopGameSpec; canonicalGameJson: string;
  compatibleMass: number; startingPot: ChipCount; evBasis: 'incremental-from-study-root'; utilitySum: ChipCount;
  state: CoreState; actions: CoreAction[]; policyAvailable: false;
  settlement: null | { stacks: [ChipCount, ChipCount]; netChips: [number, number]; returned: [ChipCount, ChipCount]; awardedPot: ChipCount; winner: 0 | 1 | null };
  memory: {
    layout: string; complete: boolean; visitedHistories: number; treeNodes: number;
    decisionNodes: number; comboActionCells: number; regretAverageBytes: number;
    frozenPolicyBytes: number; actionEvBytes: number; metadataBytes: number;
    scratchBytes: number; estimatedPeakBytes: number | null; softGoalBytes: number;
    exceedsSoftGoal: boolean | null; allocationAuthorized: false;
  };
}
export type CoreReply = { schemaVersion: 1; ok: true; result: CoreInspection }
  | { schemaVersion: 1; ok: false; error: { code: string; message: string } };
