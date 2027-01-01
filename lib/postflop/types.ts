import type { ExpansionSize } from './expansion';
import type { LiveCommand, LiveFrame } from './live-types';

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

export interface RiverOptions { targetPotFraction: number; memoryBudgetBytes: number }
export type FlopInitialization = 'learned' | 'conditioned';
export type TrainingSchedule = 'classic' | 'wide-flop' | 'wide-flop-runout' | 'wide-flop-dense'
  | 'wide-flop-extended' | 'wide-flop-batched' | 'wide-flop-batched-extended' | 'wide-flop-seeded'
  | 'wide-flop-compact' | 'wide-flop-accelerated' | 'wide-flop-priority' | 'wide-flop-adaptive' | 'wide-flop-selective'
  | 'wide-flop-cycle' | 'wide-flop-active' | 'wide-flop-learned' | 'wide-flop-conditioned';
export interface AdaptiveAudit {
  screenedCandidates: number;
  legalCandidates: number;
  warmStart: boolean;
}
export interface RiverSnapshot {
  /** Frozen source strategy key and positive regret strength for independent replay. */
  warmStart?: [string, number];
  schemaVersion: 1; algorithm: string; gameKey: string; strategyKey: string; iterations: number;
  nodes: number; comboActionCells: number; estimatedPeakBytes: number; evBasis: 'incremental-from-study-root';
  geometryNodes: number; boardContexts: number; boardKernels: number; layout: string;
  quality: {
    profileValueBb: [number, number]; bestResponseValueBb: [number, number]; responseGainBb: [number, number];
    nashConvBb: number; exploitabilityBb: number; startingPotBb: number;
    requestedTargetBb: number; requestedPotFraction: number; attainedPotFraction: number;
    probabilityResidual: number; conservationResidualBb: number; qualified: boolean;
  };
}
/** An intermediate best-response check cannot be used to request a view. */
export type RiverCheckpoint = Pick<RiverSnapshot, 'iterations' | 'gameKey' | 'quality'>;
export interface RiverView {
  gameKey: string; strategyKey: string; path: string[]; nodeId: number; state: CoreState; actions: CoreAction[];
  reachProbability: number; zeroReach: boolean; terminalValueBb: [number, number] | null;
  /** Empty at decision/terminal nodes. Paths use reserved card:<integer> events. */
  chanceCards: Array<{ card: number; probability: number | null }>;
  rows: Array<{ comboKey: number; posteriorWeight: number; probabilities: number[]; actionEvBb: Array<number | null>; policyEvBb: number | null }>;
}
export interface SolvePhases { assetInitializationMs: number; preparationMs: number; trainingMs: number; qualificationMs: number; firstViewMs: number }
export interface RiverRuntime {
  elapsedMs: number;
  clientElapsedMs?: number;
  computeThreads?: 1 | 4 | 8 | 10;
  allocatorPeakBytes: number;
  wasmMemoryBytes: number;
  phases?: SolvePhases;
  auditPhases?: { preparationMs: number; trainingMs: number; qualificationMs: number; comparisonMs: number };
}
export interface ExpandedCandidate {
  path: string[];
  actor: 0 | 1;
  actionId: string;
  wagerTargetChips: ChipCount;
  gainBb: number;
}
export interface ExpandedAudit {
  baseGameKey: string;
  baseStrategyKey: string;
  expandedGameKey: string;
  expandedStrategyKey: string;
  startingPotBb: number;
  profileValueBb: [number, number];
  restrictedBestResponseValueBb: [number, number];
  expandedBestResponseValueBb: [number, number];
  restrictedNashConvBb: number;
  expandedNashConvBb: number;
  expandedExploitabilityBb: number;
  responseGainBb: [number, number];
  addedResponseGainBb: [number, number];
  candidates: ExpandedCandidate[];
}
export interface RiverTrial {
  size: ExpansionSize;
  snapshot: RiverSnapshot;
  audit: ExpandedAudit;
}
export interface RetainedPolicy {
  additions: ExpansionSize[];
  snapshot: RiverSnapshot;
  audit?: ExpandedAudit;
}
type AuditRequestIdentity = { schemaVersion: 1; jobId: number; gameKey: string; strategyKey: string; requestId: number };
export type RiverRequest =
  | { schemaVersion: 1; kind: 'start'; jobId: number; game: PostflopGameSpec; options: RiverOptions; initialization?: FlopInitialization }
  | { schemaVersion: 1; kind: 'view'; jobId: number; strategyKey: string; requestId: number; path: string[]; restore?: boolean }
  | (AuditRequestIdentity & { kind: 'audit' | 'cancel-audit'; adaptive?: boolean })
  | (AuditRequestIdentity & { kind: 'activate-policy'; targetGameKey: string; targetStrategyKey: string; path: string[] })
  | (AuditRequestIdentity & { kind: 'end-live' })
  | (AuditRequestIdentity & { kind: 'live'; command: LiveCommand });
export type RiverResponse =
  | { schemaVersion: 1; kind: 'progress'; jobId: number; gameKey: string; iterations: number; snapshot: RiverCheckpoint | null; runtime: RiverRuntime }
  | { schemaVersion: 1; kind: 'complete'; jobId: number; gameKey: string; snapshot: RiverSnapshot; view: RiverView; runtime: RiverRuntime }
  | { schemaVersion: 1; kind: 'view'; jobId: number; gameKey: string; requestId: number; view: RiverView; review?: RiverView }
  | (AuditRequestIdentity & { kind: 'audit-progress'; expandedGameKey: string; iterations: number; checkpoint: RiverCheckpoint | null })
  | (AuditRequestIdentity & { kind: 'audit'; adaptive?: AdaptiveAudit; expandedSnapshot: RiverSnapshot; audit: ExpandedAudit; runtime: RiverRuntime; combinedEstimatedPeakBytes: number; riverTrials?: RiverTrial[]; retainedPolicy?: RetainedPolicy })
  | (AuditRequestIdentity & { kind: 'audit-unverified'; reason: string; runtime?: RiverRuntime })
  | (AuditRequestIdentity & { kind: 'policy-activated'; snapshot: RiverSnapshot; view: RiverView; review?: RiverView; runtime: RiverRuntime })
  | (AuditRequestIdentity & { kind: 'policy-unavailable'; reason: string })
  | (AuditRequestIdentity & { kind: 'live'; frame: LiveFrame })
  | (AuditRequestIdentity & { kind: 'live-unavailable'; reason: string })
  | { schemaVersion: 1; kind: 'error'; jobId: number; gameKey: string | null; message: string; requestId?: number };
