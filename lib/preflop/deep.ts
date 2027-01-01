import depth100 from '@/data/preflop/deep-100.json';
import depth200 from '@/data/preflop/deep-200.json';
import { comboLabelToCombos, handClassLabel, weightsToRange } from '@/lib/cards';
import type { Range } from '@/lib/cards';

export type DeepDepth = 100 | 200;
export type DeepAction = 'fold' | 'call' | 'raise';
export type DeepLine = 'single' | 'threeBet' | 'fourBet' | 'fiveBet';

export const DEEP_DECISIONS = Object.freeze([
  'open', 'vsOpen', 'vsThreeBet', 'vsFourBet', 'vsFiveBet', 'vsJam',
] as const);
export type DeepDecision = typeof DEEP_DECISIONS[number];

type Seat = 0 | 1;
type ClassWeights = Readonly<Record<string, number>>;
type Frequencies = Readonly<Record<string, readonly number[]>>;

export interface DeepPreflopDecision {
  readonly actor: Seat; // 0 = BTN/SB, 1 = BB
  readonly actions: readonly DeepAction[];
  readonly raiseToBb?: number;
  readonly frequencies: Frequencies;
  /** The per-combo likelihood of this seat's earlier actions. */
  readonly reach: ClassWeights;
  /** Action probabilities after conditioning on the public line and disjoint private cards. */
  readonly summary: readonly number[];
}

interface PolicyNode {
  readonly chart: DeepPreflopDecision;
  readonly opponentReach: ClassWeights;
  readonly facingBb: number;
  readonly dealMass: ClassWeights;
  readonly actionLossBb: Frequencies | undefined;
}

interface DeepPreflopModel {
  readonly continuationId: 'street-bucket-mccfr-v2';
  readonly holdoutNashConvBbPerHand: number;
  readonly exportMinimumPositiveProbability: number;
}

interface DeepPreflopPolicy {
  readonly model: DeepPreflopModel;
  readonly nodes: ReadonlyMap<DeepDecision, PolicyNode>;
}

const ARTIFACTS: Record<DeepDepth, unknown> = { 100: depth100, 200: depth200 };
const POLICIES = new Map<DeepDepth, DeepPreflopPolicy>();

const RAISE = Object.freeze(['fold', 'call', 'raise'] as const);
const MODEL = {
  open: { actor: 0, actions: Object.freeze(['fold', 'raise'] as const), raiseToBb: 2.5 },
  vsOpen: { actor: 1, actions: RAISE, raiseToBb: 10 },
  vsThreeBet: { actor: 0, actions: RAISE, raiseToBb: 25 },
  vsFourBet: { actor: 1, actions: RAISE, raiseToBb: 60 },
  vsFiveBet: { actor: 0, actions: RAISE, raiseToBb: 'all-in' },
  vsJam: { actor: 1, actions: Object.freeze(['fold', 'call'] as const), raiseToBb: undefined },
} as const;

const LINE_CALLS: Record<DeepLine, DeepDecision> = {
  single: 'vsOpen',
  threeBet: 'vsThreeBet',
  fourBet: 'vsFourBet',
  fiveBet: 'vsFiveBet',
};

const CLASSES = Array.from({ length: 13 * 13 }, (_, i) => {
  const label = handClassLabel(Math.floor(i / 13), i % 13);
  return { label, combos: comboLabelToCombos(label) };
});
const FULL_REACH = Object.freeze(Object.fromEntries(CLASSES.map(({ label }) => [label, 1])));

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value);
}

function isProbability(value: unknown): value is number {
  return typeof value === 'number' && Number.isFinite(value) && value >= 0 && value <= 1;
}

function reachAfter(reach: ClassWeights, frequencies: Frequencies, action: number): ClassWeights {
  return Object.freeze(Object.fromEntries(CLASSES.map(({ label }) => [
    label, reach[label] * frequencies[label][action],
  ])));
}

function compatibleDealMass(reach: ClassWeights, opponentReach: ClassWeights, location: string): ClassWeights {
  const opponentByCard = new Float64Array(52);
  let opponentMass = 0;
  for (const { label, combos } of CLASSES) {
    const weight = opponentReach[label];
    opponentMass += weight * combos.length;
    for (const [a, b] of combos) {
      opponentByCard[a] += weight;
      opponentByCard[b] += weight;
    }
  }

  let totalMass = 0;
  const weights: Record<string, number> = {};
  for (const { label, combos } of CLASSES) {
    // The model is suit-symmetric. Each combo of this class has the same
    // compatible opponent mass, adding back the exact combo subtracted twice.
    const [a, b] = combos[0];
    const compatible = Math.max(0, opponentMass - opponentByCard[a] - opponentByCard[b] + opponentReach[label]);
    const mass = reach[label] * combos.length * compatible;
    weights[label] = mass;
    totalMass += mass;
  }
  if (!(totalMass > 0)) throw new Error(`No compatible hands reach ${location}`);
  for (const { label } of CLASSES) weights[label] /= totalMass;
  return Object.freeze(weights);
}

function summarize(dealMass: ClassWeights, frequencies: Frequencies, actionCount: number): readonly number[] {
  const summary = Array<number>(actionCount).fill(0);
  for (const { label } of CLASSES) {
    for (let action = 0; action < actionCount; action++) summary[action] += dealMass[label] * frequencies[label][action];
  }
  return Object.freeze(summary);
}

function checkedLosses(value: unknown, actionCount: number, location: string): Frequencies | undefined {
  if (value === undefined) return;
  if (!isRecord(value) || Object.keys(value).length !== CLASSES.length) throw new Error(`Invalid ${location} action losses`);
  const losses: Record<string, readonly number[]> = {};
  for (const { label } of CLASSES) {
    const row = value[label];
    if (!Array.isArray(row) || row.length !== actionCount ||
        !row.every(loss => typeof loss === 'number' && Number.isFinite(loss) && loss >= 0)) {
      throw new Error(`Invalid ${location} action losses for ${label}`);
    }
    losses[label] = Object.freeze([...row]);
  }
  return Object.freeze(losses);
}

function policy(depth: DeepDepth): DeepPreflopPolicy {
  if (depth !== 100 && depth !== 200) throw new Error(`Unsupported deep preflop depth ${depth}`);
  const cached = POLICIES.get(depth);
  if (cached) return cached;

  const artifact = ARTIFACTS[depth];
  if (!isRecord(artifact) || artifact.schema !== 'hu-deep-preflop-v1' || artifact.depthBb !== depth ||
      !isRecord(artifact.nodes) || Object.keys(artifact.nodes).length !== DEEP_DECISIONS.length) {
    throw new Error(`Invalid ${depth} BB preflop strategy`);
  }
  if (!isRecord(artifact.model) || artifact.model.continuationId !== 'street-bucket-mccfr-v2') {
    throw new Error(`Unsupported ${depth} BB preflop continuation model`);
  }
  const { continuationId, holdoutNashConvBbPerHand, exportMinimumPositiveProbability } = artifact.model;
  if (typeof holdoutNashConvBbPerHand !== 'number' || !Number.isFinite(holdoutNashConvBbPerHand) ||
      holdoutNashConvBbPerHand < 0 || !isProbability(exportMinimumPositiveProbability)) {
    throw new Error(`Invalid ${depth} BB preflop validation metrics`);
  }
  const model = Object.freeze({ continuationId, holdoutNashConvBbPerHand, exportMinimumPositiveProbability });

  const nodes = new Map<DeepDecision, PolicyNode>();
  const reaches: [ClassWeights, ClassWeights] = [FULL_REACH, FULL_REACH];
  let facingBb = 1;
  for (const decision of DEEP_DECISIONS) {
    const { actor, actions, raiseToBb: sizing } = MODEL[decision];
    const raiseToBb = sizing === 'all-in' ? depth : sizing;
    const location = `${depth} BB preflop decision ${decision}`;
    const raw = artifact.nodes[decision];
    if (!isRecord(raw)) throw new Error(`Invalid ${location}`);
    const { actions: rawActions, frequencies: rawFrequencies } = raw;
    if (raw.actor !== actor || raw.raiseToBb !== raiseToBb ||
        !Array.isArray(rawActions) || rawActions.length !== actions.length ||
        !actions.every((action, i) => rawActions[i] === action) || !isRecord(rawFrequencies) ||
        Object.keys(rawFrequencies).length !== CLASSES.length) {
      throw new Error(`Invalid ${location}`);
    }

    const frequencies: Record<string, readonly number[]> = {};
    for (const { label } of CLASSES) {
      const row = rawFrequencies[label];
      if (!Array.isArray(row) || row.length !== actions.length || !row.every(isProbability) ||
          row.some(value => value > 0 && value < model.exportMinimumPositiveProbability) ||
          Math.abs(row.reduce((sum, value) => sum + value, 0) - 1) > 1e-8) {
        throw new Error(`Invalid ${location} probabilities for ${label}`);
      }
      frequencies[label] = Object.freeze([...row]);
    }

    const reach = reaches[actor];
    const opponentReach = reaches[actor === 0 ? 1 : 0];
    const dealMass = compatibleDealMass(reach, opponentReach, location);
    const chart = Object.freeze({
      actor, actions, raiseToBb, frequencies: Object.freeze(frequencies), reach,
      summary: summarize(dealMass, frequencies, actions.length),
    });
    const actionLossBb = checkedLosses(raw.actionLossBb, actions.length, location);
    nodes.set(decision, { chart, opponentReach, facingBb, dealMass, actionLossBb });
    if (raiseToBb !== undefined) {
      reaches[actor] = reachAfter(reach, frequencies, actions.length - 1);
      facingBb = raiseToBb;
    }
  }

  const parsed = { model, nodes };
  POLICIES.set(depth, parsed);
  return parsed;
}

export function deepPreflopModel(depth: DeepDepth): DeepPreflopModel {
  return policy(depth).model;
}

export function deepPreflop(depth: DeepDepth, decision: DeepDecision): DeepPreflopDecision {
  return policyNode(depth, decision).chart;
}

function policyNode(depth: DeepDepth, decision: DeepDecision): PolicyNode {
  const node = policy(depth).nodes.get(decision);
  if (!node) throw new Error(`Unsupported deep preflop decision ${decision}`);
  return node;
}

/** Class mass conditional on both earlier action sequences and disjoint private cards. */
export function deepPolicy(depth: DeepDepth, decision: DeepDecision):
  { chart: DeepPreflopDecision; dealMass: ClassWeights; actionLossBb: Frequencies | undefined } {
  const { chart, dealMass, actionLossBb } = policyNode(depth, decision);
  return { chart, dealMass, actionLossBb };
}

/** Flop-entry reach factors before accounting for the board, ordered BB then BTN/SB. */
export function deepFlop(depth: DeepDepth, line: DeepLine): { ranges: [Range, Range]; potBb: number; stackBb: number } {
  if (typeof line !== 'string' || !Object.hasOwn(LINE_CALLS, line)) {
    throw new Error(`Unsupported deep preflop line ${line}`);
  }
  const { chart, opponentReach, facingBb } = policy(depth).nodes.get(LINE_CALLS[line])!;
  const call = chart.actions.indexOf('call');
  if (!(chart.summary[call] > 0)) throw new Error(`No compatible hands reach the ${depth} BB ${line} flop`);

  const caller = weightsToRange(reachAfter(chart.reach, chart.frequencies, call));
  const raiser = weightsToRange(opponentReach);
  return {
    ranges: chart.actor === 1 ? [caller, raiser] : [raiser, caller],
    potBb: 2 * facingBb,
    stackBb: depth - facingBb,
  };
}
