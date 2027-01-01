import { isKey, requireData, samePath, validateActions, validPath } from './protocol';
import type { RiverSnapshot, RiverView } from './types';

export const DECISION_EV_TOLERANCE_BB = 0.1;
export const DECISION_FREQUENCY_TOLERANCE = 0.05;
export const DECISION_RARE_REACH = 0.0001;
export const DECISION_MIN_CHECKPOINTS = 3;

export interface DecisionCheckRequest {
  path: string[];
  actor: 0 | 1;
  comboKey: number;
}

export type DecisionCheckReason =
  | 'insufficient-checkpoints'
  | 'missing-combo'
  | 'missing-action-ev'
  | 'zero-reach'
  | 'zero-combo-reach'
  | 'rare-path'
  | 'action-ev-drift'
  | 'frequency-drift'
  | 'local-regret';

interface CheckpointSummary {
  strategyKey: string;
  iterations: number;
  nashConvBb: number;
  reachProbability: number;
  chanceAdjustedReach: number;
  comboWeight: number | null;
  /** Best single modeled action EV minus this combo's mixed-policy EV. */
  localRegretBb: number | null;
}

interface ActionObservation {
  evBb: number | null;
  probability: number | null;
}

export interface DecisionCheck {
  request: DecisionCheckRequest;
  gameKey: string;
  status: 'within-tolerance' | 'outside-tolerance' | 'unverified';
  reasons: DecisionCheckReason[];
  checkpoints: CheckpointSummary[];
  actions: Array<{
    actionId: string;
    /** In the same order as checkpoints, with the original frozen policy first. */
    values: ActionObservation[];
    evDriftBb: number | null;
    frequencyDrift: number | null;
  }>;
  maxActionEvDriftBb: number | null;
  maxFrequencyDrift: number | null;
  maxLocalRegretBb: number | null;
}

interface DecisionCheckpoint {
  snapshot: RiverSnapshot;
  view: RiverView;
}

const probability = (value: number) => Number.isFinite(value) && value >= 0 && value <= 1 + 1e-9;

export function validateDecisionCheckRequest(value: unknown): asserts value is DecisionCheckRequest {
  requireData(value !== null && typeof value === 'object' && !Array.isArray(value), 'decision check request');
  const request = value as DecisionCheckRequest;
  requireData(validPath(request.path) && Array.from(request.path).every(event => event !== undefined) &&
    (request.actor === 0 || request.actor === 1) && Number.isInteger(request.comboKey) &&
    request.comboKey >= 0 && request.comboKey < 1326, 'decision check path, actor or combo');
}

function chanceAdjustedReach(view: RiverView) {
  const draws = view.path.filter(event => event.startsWith('card:')).length;
  const boardLength = view.state.board.length;
  requireData(boardLength >= 3 + draws && boardLength <= 5, 'decision check chance path');
  // Remove the per-deal chance factors (1/45 for the turn, 1/44 for the river).
  // This still reflects blockers and makes rarity informative on exact runouts.
  let reach = view.reachProbability;
  for (let i = 1; i <= draws; i++) reach *= 48 - boardLength + i;
  return Math.min(1, reach);
}

function readCombo(view: RiverView, comboKey: number) {
  const matches = view.rows.filter(row => row.comboKey === comboKey);
  requireData(matches.length <= 1, 'decision check duplicate combo');
  const row = matches[0];
  if (!row) return null;
  requireData(probability(row.posteriorWeight) && (!view.zeroReach || row.posteriorWeight === 0),
    'decision check combo reach');
  requireData(row.probabilities.length === view.actions.length && [...row.probabilities].every(probability) &&
    Math.abs(row.probabilities.reduce((sum, p) => sum + p, 0) - 1) <= 1e-8, 'decision check combo frequencies');
  requireData(row.actionEvBb.length === view.actions.length &&
    [...row.actionEvBb].every(ev => ev === null || Number.isFinite(ev)), 'decision check action EVs');
  if (!row.actionEvBb.every(ev => ev !== null)) {
    requireData(row.policyEvBb === null, 'decision check undefined policy EV');
    return { row, localRegretBb: null };
  }
  const policyEvBb = row.actionEvBb.reduce((sum, ev, i) => sum + ev * row.probabilities[i], 0);
  requireData(row.policyEvBb !== null && Number.isFinite(row.policyEvBb) && Number.isFinite(policyEvBb) &&
    Math.abs(row.policyEvBb - policyEvBb) <= 1e-8 * Math.max(1, Math.abs(policyEvBb)), 'decision check policy EV');
  const localRegretBb = Math.max(0, Math.max(...row.actionEvBb) - policyEvBb);
  requireData(Number.isFinite(localRegretBb), 'decision check local regret');
  return { row, localRegretBb };
}

function driftAcrossCheckpoints(values: Array<number | null>): number | null {
  const observed = values.filter(value => value !== null);
  if (observed.length < 2) return null;
  const drift = Math.max(...observed) - Math.min(...observed);
  requireData(Number.isFinite(drift), 'decision check drift');
  return drift;
}

function maximum(values: Array<number | null>): number | null {
  const observed = values.filter(value => value !== null);
  return observed.length ? Math.max(...observed) : null;
}

function exceeds(value: number | null, tolerance: number) {
  return value !== null && value > tolerance + 1e-12;
}

/**
 * Compare finite observations of one exact decision under qualified frozen policies.
 * The tolerance describes the observed checkpoints only.
 */
export function assessDecisionCheck(
  request: DecisionCheckRequest, samples: readonly DecisionCheckpoint[],
): DecisionCheck {
  validateDecisionCheckRequest(request);
  requireData(samples.length > 0, 'decision check original policy');
  const original = samples[0];
  const gameKey = original.snapshot.gameKey;
  const board = original.view.state.board;
  validateActions(original.view.actions);
  const actionIds = original.view.actions.map(action => action.id);
  requireData(actionIds.length > 0, 'decision check original actions');

  const reasons = new Set<DecisionCheckReason>();
  const checkpoints: CheckpointSummary[] = [];
  const observations: ActionObservation[][] = [];
  const strategyKeys = new Set<string>();
  let lastIteration = 0;
  for (const { snapshot, view } of samples) {
    requireData(isKey(gameKey) && snapshot.gameKey === gameKey && view.gameKey === gameKey &&
      isKey(snapshot.strategyKey) && view.strategyKey === snapshot.strategyKey &&
      !strategyKeys.has(snapshot.strategyKey) && snapshot.evBasis === 'incremental-from-study-root', 'decision check policy identity');
    requireData(Number.isSafeInteger(snapshot.iterations) && snapshot.iterations > lastIteration &&
      snapshot.quality.qualified === true && Number.isFinite(snapshot.quality.nashConvBb) &&
      Number.isFinite(snapshot.quality.requestedTargetBb) && snapshot.quality.requestedTargetBb > 0 &&
      snapshot.quality.nashConvBb >= 0 && snapshot.quality.nashConvBb <= snapshot.quality.requestedTargetBb,
    'decision check qualified iteration order');
    requireData(samePath(request.path, view.path) && view.state.phase === 'decision' &&
      view.state.toAct === request.actor && view.state.board.length === board.length &&
      board.every((card, index) => card === view.state.board[index]), 'decision check path, actor or board');
    validateActions(view.actions);
    const actionOrder = actionIds.map(id => view.actions.findIndex(action => action.id === id));
    requireData(view.actions.length === actionIds.length && actionOrder.every(index => index >= 0), 'decision check modeled actions');
    requireData(probability(view.reachProbability) && view.zeroReach === (view.reachProbability === 0), 'decision check public reach');
    strategyKeys.add(snapshot.strategyKey);
    lastIteration = snapshot.iterations;

    const reach = chanceAdjustedReach(view);
    const combo = readCombo(view, request.comboKey);
    if (view.zeroReach) reasons.add('zero-reach');
    else if (reach < DECISION_RARE_REACH) reasons.add('rare-path');
    if (!combo) reasons.add('missing-combo');
    else {
      if (!view.zeroReach && combo.row.posteriorWeight === 0) reasons.add('zero-combo-reach');
      if (combo.localRegretBb === null) reasons.add('missing-action-ev');
    }
    checkpoints.push({
      strategyKey: snapshot.strategyKey,
      iterations: snapshot.iterations,
      nashConvBb: snapshot.quality.nashConvBb,
      reachProbability: view.reachProbability,
      chanceAdjustedReach: reach,
      comboWeight: combo?.row.posteriorWeight ?? null,
      localRegretBb: combo?.localRegretBb ?? null,
    });
    observations.push(actionOrder.map(index => ({
      evBb: combo?.row.actionEvBb[index] ?? null,
      probability: combo?.row.probabilities[index] ?? null,
    })));
  }

  const unreliableReachOrValues = reasons.size > 0;
  const actions = actionIds.map((actionId, index) => {
    const values = observations.map(observation => observation[index]);
    return {
      actionId,
      values,
      evDriftBb: driftAcrossCheckpoints(values.map(value => value.evBb)),
      frequencyDrift: driftAcrossCheckpoints(values.map(value => value.probability)),
    };
  });
  const maxActionEvDriftBb = maximum(actions.map(action => action.evDriftBb));
  const maxFrequencyDrift = maximum(actions.map(action => action.frequencyDrift));
  const maxLocalRegretBb = maximum(checkpoints.map(checkpoint => checkpoint.localRegretBb));
  const insufficient = checkpoints.length < DECISION_MIN_CHECKPOINTS;
  if (insufficient) reasons.add('insufficient-checkpoints');
  if (exceeds(maxActionEvDriftBb, DECISION_EV_TOLERANCE_BB)) reasons.add('action-ev-drift');
  if (exceeds(maxFrequencyDrift, DECISION_FREQUENCY_TOLERANCE)) reasons.add('frequency-drift');
  if (exceeds(maxLocalRegretBb, DECISION_EV_TOLERANCE_BB)) reasons.add('local-regret');
  const outsideTolerance = reasons.has('action-ev-drift') || reasons.has('frequency-drift') || reasons.has('local-regret');
  const status = unreliableReachOrValues ? 'unverified' :
    outsideTolerance ? 'outside-tolerance' : insufficient ? 'unverified' : 'within-tolerance';

  return {
    request: { ...request, path: [...request.path] },
    gameKey,
    status,
    reasons: [...reasons],
    checkpoints,
    actions,
    maxActionEvDriftBb,
    maxFrequencyDrift,
    maxLocalRegretBb,
  };
}
