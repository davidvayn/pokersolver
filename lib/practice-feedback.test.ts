import { describe, expect, it } from 'vitest';
import { gradePolicyChoice, policyValueComparison } from './practice-grading';
import type { PolicyNode } from './practice-types';

// Same failure pattern as the served 22 opening row: the frequency target and
// continuation-value estimates disagree. Grading must not certify the loss.
const node: PolicyNode = {
  stateHash: 'a'.repeat(64), bestActionId: 'call', bestActionEvBb: 0.7712009780943571,
  actions: [
    { id: 'fold', kind: 'fold', label: 'Fold', probability: 0.8, evBb: -0.5,
      standardErrorBb: 0, confidence: 'high' },
    { id: 'call', kind: 'call', label: 'Call', probability: 0.2, evBb: 0.7712009780943571,
      standardErrorBb: 0.008656839487030013, confidence: 'low' },
  ],
};

describe('Practice policy/EV consistency', () => {
  it('propagates the uncertainty of the comparison, not just the chosen action', () => {
    expect(gradePolicyChoice(node, 'fold')).toMatchObject({
      grade: 'perfect', chosenActionEvBb: -0.5,
      evLossBb: 1.271200978094357, confidence: 'low', lowConfidence: true,
    });
  });
  it('does not force probabilities to follow EVs or trust stale best-EV metadata', () => {
    const before = structuredClone(node);
    expect(gradePolicyChoice({...node, bestActionEvBb: 99}, 'call').evLossBb).toBe(0);
    expect(policyValueComparison(node.actions)).toMatchObject({gapBb: 1.271200978094357, disagreement: true, complete: true});
    expect(node).toEqual(before);
  });
  it('checks every tied top-frequency action, but tolerates small/noisy reversals', () => {
    const tied = node.actions.map(a => ({...a, probability: 0.5}));
    expect(policyValueComparison(tied).disagreement).toBe(true);
    expect(policyValueComparison(tied.map(a => ({...a, evBb: 0}))).disagreement).toBe(false);
    const close = node.actions.map((a, i) => ({...a, evBb: i * 0.001}));
    expect(policyValueComparison(close).disagreement).toBe(false);
    const noisy = node.actions.map(a => ({...a, standardErrorBb: 1}));
    expect(policyValueComparison(noisy).disagreement).toBe(false);
  });
  it('keeps unavailable values unavailable and cannot certify partial comparisons', () => {
    const partial = {...node, actions: node.actions.map((a,i) => i ? {...a, evBb: null, standardErrorBb: null, confidence: 'unavailable' as const} : a)};
    expect(policyValueComparison(partial.actions)).toMatchObject({complete: false, disagreement: false});
    expect(gradePolicyChoice(partial, 'fold').lowConfidence).toBe(true);
    expect(gradePolicyChoice(partial, 'call')).toMatchObject({evLossBb: null, confidence: 'unavailable'});
  });
});
