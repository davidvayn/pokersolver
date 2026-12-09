import type {
  ConfidenceLevel,
  PolicyAction,
  PolicyNode,
  PracticeGrade,
} from '@/lib/practice-types';

export interface GradeResult {
  chosenActionEvBb: number | null;
  bestActionEvBb: number | null;
  evLossBb: number | null;
  chosenActionProbability: number;
  bestActionProbability: number;
  grade: PracticeGrade;
  confidence: ConfidenceLevel;
  lowConfidence: boolean;
}

export const MIN_PRACTICE_ACTION_FREQUENCY_GAP = 0.05;

/** Frequencies and action values are different measurements, not interchangeable
 * rankings. In particular, the legacy continuation oracle has model bias not
 * covered by its chance-sampling SE. Never manufacture a mix from these EVs. */
export function policyValueComparison(actions: readonly PolicyAction[]) {
  const valued = actions.filter(
    (a): a is PolicyAction & { evBb: number } => a.evBb !== null && Number.isFinite(a.evBb)
  );
  const best = valued.reduce<(typeof valued)[number] | null>(
    (a, b) => !a || b.evBb > a.evBb ? b : a, null
  );
  const topProbability = Math.max(0, ...actions.map(a => a.probability));
  const top = valued.filter(a => a.probability >= topProbability - 1e-9)
    .reduce<(typeof valued)[number] | null>((a, b) => !a || b.evBb < a.evBb ? b : a, null);
  const gapBb = best && top ? Math.max(0, best.evBb - top.evBb) : null;
  // A diagnostic noise screen, NOT a confidence interval or equilibrium test.
  // A small ordering reversal inside sampling noise is not evidence of a bug.
  const noiseBb = best && top ? 2 * ((best.standardErrorBb ?? 0) + (top.standardErrorBb ?? 0)) : 0;
  const disagreement = gapBb !== null && gapBb > Math.max(0.01, noiseBb) + 1e-9;
  return {
    bestEvBb: best?.evBb ?? null,
    gapBb,
    disagreement,
    complete: valued.length === actions.length && actions.length > 0,
  };
}

export function gradePolicyFrequency(
  chosenProbability: number,
  bestProbability: number,
  found = true
): PracticeGrade {
  if (
    !found ||
    !Number.isFinite(chosenProbability) ||
    !Number.isFinite(bestProbability) ||
    chosenProbability <= 0.01 ||
    bestProbability <= 0
  ) {
    return 'blunder';
  }
  if (chosenProbability >= bestProbability - 1e-9) return 'perfect';
  const relativeFrequency = chosenProbability / bestProbability;
  if (relativeFrequency + 1e-9 >= 0.8) return 'excellent';
  if (relativeFrequency + 1e-9 >= 0.5) return 'good';
  if (relativeFrequency + 1e-9 >= 0.25) return 'inaccuracy';
  if (relativeFrequency + 1e-9 >= 0.1) return 'mistake';
  return 'blunder';
}

export function gradePolicyChoice(
  node: PolicyNode,
  chosenActionId: string
): GradeResult {
  const chosen = node.actions.find((action) => action.id === chosenActionId);
  const bestProbability = Math.max(
    0,
    ...node.actions.map((action) => action.probability)
  );
  if (!chosen) {
    return {
      chosenActionEvBb: null,
      bestActionEvBb: node.bestActionEvBb,
      evLossBb: null,
      chosenActionProbability: 0,
      bestActionProbability: bestProbability,
      grade: 'blunder',
      confidence: 'unavailable',
      lowConfidence: true,
    };
  }
  const comparison = policyValueComparison(node.actions);
  const best = comparison.bestEvBb;
  const loss =
    chosen.evBb === null || best === null
      ? null
      : Math.max(0, best - chosen.evBb);
  // Loss is a comparison with the entire action set. A certain fold payoff
  // cannot certify the estimated continuation values it is compared against.
  const confidence: ConfidenceLevel = chosen.evBb === null ? 'unavailable'
    : comparison.disagreement || !comparison.complete || node.actions.some(a => a.confidence !== 'high')
      ? 'low' : chosen.confidence;
  return {
    chosenActionEvBb: chosen.evBb,
    bestActionEvBb: best,
    evLossBb: loss,
    chosenActionProbability: chosen.probability,
    bestActionProbability: bestProbability,
    grade: gradePolicyFrequency(chosen.probability, bestProbability),
    confidence,
    lowConfidence: confidence !== 'high',
  };
}

export function practiceActionChoices<T extends { id: string; probability: number }>(
  actions: T[]
): T[] {
  if (actions.length < 2) return [];
  const ranked = [...actions].sort(
    (first, second) => second.probability - first.probability
  );
  const best = ranked[0];
  const alternative = ranked
    .slice(1)
    .find(
      (action) =>
        best.probability - action.probability >
        MIN_PRACTICE_ACTION_FREQUENCY_GAP + 1e-9
    );
  if (!alternative) return [];
  const selected = new Set([best.id, alternative.id]);
  return actions.filter((action) => selected.has(action.id));
}

export function hasClearPracticeDecision<T extends {
  id: string;
  probability: number;
}>(actions: T[]): boolean {
  return practiceActionChoices(actions).length === 2;
}

export function playableActionChoices<T extends { id: string; probability: number }>(
  actions: T[]
): T[] {
  const choices = practiceActionChoices(actions);
  if (choices.length > 0) return choices;
  if (actions.length <= 2) return actions;
  const ranked = [...actions].sort(
    (first, second) => second.probability - first.probability
  );
  const topTwo = new Set([ranked[0].id, ranked[1].id]);
  return actions.filter((action) => topTwo.has(action.id));
}

export function validatePolicyNode(node: PolicyNode): string[] {
  const errors: string[] = [];
  if (!/^[a-f0-9]{64}$/.test(node.stateHash)) {
    errors.push('State hash must be a 64-character SHA-256 hex digest');
  }
  if (node.actions.length === 0) errors.push('Policy node has no actions');
  const ids = new Set<string>();
  let sum = 0;
  for (const action of node.actions) {
    if (ids.has(action.id)) errors.push(`Duplicate action ${action.id}`);
    ids.add(action.id);
    if (!Number.isFinite(action.probability) || action.probability < 0) {
      errors.push(`Invalid probability for ${action.id}`);
    } else {
      sum += action.probability;
    }
    if (!['high', 'low', 'unavailable'].includes(action.confidence)) {
      errors.push(`Invalid confidence for ${action.id}`);
    }
    const invalidEv =
      action.evBb === null
        ? action.standardErrorBb !== null
        : !Number.isFinite(action.evBb) ||
          (action.standardErrorBb !== null &&
            (!Number.isFinite(action.standardErrorBb) ||
              action.standardErrorBb < 0)) ||
          (action.standardErrorBb === null && action.confidence === 'high');
    if (invalidEv) {
      errors.push(`Invalid action EV data for ${action.id}`);
    }
  }
  if (Math.abs(sum - 1) > 1e-6) {
    errors.push(`Action probabilities sum to ${sum}`);
  }
  if (node.bestActionId !== null && !ids.has(node.bestActionId)) {
    errors.push('Best action is absent from the action list');
  }
  return errors;
}

export function samplePolicyAction<T extends { probability: number }>(
  actions: T[],
  random: () => number = Math.random
): T {
  if (actions.length === 0) throw new Error('Cannot sample an empty policy');
  const roll = random();
  let cumulative = 0;
  for (const action of actions) {
    cumulative += action.probability;
    if (roll < cumulative) return action;
  }
  return actions[actions.length - 1];
}
