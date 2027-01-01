import { describe, expect, it } from 'vitest';
import { comboKey, parseCard } from '@/lib/cards';
import { assessDecisionCheck, validateDecisionCheckRequest } from './decision-check';
import type { DecisionCheckRequest } from './decision-check';
import { testGame, testSnapshot, testView } from './test-support';

const request: DecisionCheckRequest = {
  path: ['wager:3000'], actor: 1, comboKey: comboKey(parseCard('Ks'), parseCard('7c')),
};
const otherK7 = comboKey(parseCard('Kh'), parseCard('7c'));

function sample(
  i: number, { callEv = -0.015, callFrequency = 0.45, reach = 0.05, check = request } = {},
) {
  const game = testGame(check.path.some(id => id.startsWith('card:')) ? [0, 5, 10] : undefined);
  const snapshot = { ...testSnapshot(game), iterations: 64 * (i + 1), strategyKey: String(i).repeat(64) };
  const view = testView(game, check.path);
  view.strategyKey = snapshot.strategyKey;
  view.reachProbability = reach;
  view.zeroReach = reach === 0;
  view.actions = [
    { id: 'fold', kind: 'fold', target: null, allIn: false },
    { id: 'call', kind: 'call', target: null, allIn: false },
  ];
  view.rows = [
    { comboKey: otherK7, posteriorWeight: reach ? 0.9 : 0, probabilities: [1, 0], actionEvBb: [0, i + 20], policyEvBb: 0 },
    {
      comboKey: check.comboKey, posteriorWeight: reach ? 0.1 : 0, probabilities: [1 - callFrequency, callFrequency],
      actionEvBb: [0, callEv], policyEvBb: callFrequency * callEv,
    },
  ];
  return { snapshot, view };
}

describe('exact decision checkpoint check', () => {
  it('reports small differences across three qualified policies using the requested exact combo', () => {
    const observations = [sample(0), sample(1, { callEv: 0.01 }), sample(2, { callFrequency: 0.46 })];
    const result = assessDecisionCheck(request, observations);
    expect(result).toMatchObject({ status: 'within-tolerance', reasons: [], request });
    expect(result.checkpoints.map(checkpoint => checkpoint.iterations)).toEqual([64, 128, 192]);
    expect(result.maxActionEvDriftBb).toBeCloseTo(0.025);
    expect(result.maxFrequencyDrift).toBeCloseTo(0.01);
    expect(result.maxLocalRegretBb).toBeCloseTo(0.0069);
    expect(result.actions[1]).toMatchObject({
      actionId: 'call',
      values: [
        { evBb: -0.015, probability: 0.45 }, { evBb: 0.01, probability: 0.45 }, { evBb: -0.015, probability: 0.46 },
      ],
    });
  });

  it('detects K7 call deterioration despite aggregate qualification at every checkpoint', () => {
    const result = assessDecisionCheck(request, [
      sample(0, { callEv: -0.415, callFrequency: 0.46 }),
      sample(1, { callEv: -1.72, callFrequency: 0.27 }),
      sample(2, { callEv: -1.85, callFrequency: 0.25 }),
    ]);
    expect(result.status).toBe('outside-tolerance');
    expect(result.reasons).toEqual(['action-ev-drift', 'frequency-drift', 'local-regret']);
    expect(result.maxActionEvDriftBb).toBeCloseTo(1.435);
    expect(result.maxFrequencyDrift).toBeCloseTo(0.21);
    expect(result.checkpoints.at(-1)?.localRegretBb).toBeCloseTo(0.4625);
  });

  it('accounts for intervening checkpoint excursions, including frequency-only drift', () => {
    const result = assessDecisionCheck(request, [sample(0), sample(1, { callFrequency: 0.6 }), sample(2)]);
    expect(result.status).toBe('outside-tolerance');
    expect(result.reasons).toEqual(['frequency-drift']);
    expect(result.maxFrequencyDrift).toBeCloseTo(0.15);
  });

  it('independently flags a stable but costly mix', () => {
    const result = assessDecisionCheck(request, [0, 1, 2].map(i => sample(i, { callEv: -0.5, callFrequency: 0.25 })));
    expect(result).toMatchObject({ status: 'outside-tolerance', maxLocalRegretBb: 0.125, reasons: ['local-regret'] });
  });

  it('includes observations at the EV, frequency and regret limits', () => {
    const result = assessDecisionCheck(request, [
      sample(0, { callEv: -0.4, callFrequency: 0.25 }),
      sample(1, { callEv: -0.35, callFrequency: 0.2 }),
      sample(2, { callEv: -0.3, callFrequency: 0.2 }),
    ]);
    expect(result).toMatchObject({ status: 'within-tolerance', maxLocalRegretBb: 0.1, reasons: [] });
    expect(result.maxActionEvDriftBb).toBeCloseTo(0.1);
    expect(result.maxFrequencyDrift).toBeCloseTo(0.05);
  });

  it('keeps apparently stable decisions unverified with less than two later observations', () => {
    const result = assessDecisionCheck(request, [sample(0), sample(1)]);
    expect(result).toMatchObject({ status: 'unverified', reasons: ['insufficient-checkpoints'] });
    const baselineOnly = assessDecisionCheck(request, [sample(0)]);
    expect(baselineOnly).toMatchObject({ maxActionEvDriftBb: null, maxFrequencyDrift: null });
  });

  it('discounts the chance of exact cards while keeping rarely reached decisions unverified', () => {
    const check = {
      ...request, path: ['check', 'check', 'card:23', 'check', 'check', 'card:28', 'wager:3000'],
    };
    const ordinaryReach = 0.15 / (45 * 44);
    const observations = [0, 1, 2].map(i => sample(i, { check, reach: ordinaryReach }));
    expect(assessDecisionCheck(check, observations)).toMatchObject({ status: 'within-tolerance' });
    observations[1] = sample(1, { check, reach: 0.00001 / (45 * 44) });
    const result = assessDecisionCheck(check, observations);
    expect(result).toMatchObject({ status: 'unverified', reasons: ['rare-path'] });
    expect(result.checkpoints[0].reachProbability).toBe(ordinaryReach);
    expect(result.checkpoints[0].chanceAdjustedReach).toBeCloseTo(0.15);
    expect(result.checkpoints[1].chanceAdjustedReach).toBeCloseTo(0.00001);
  });

  it('keeps zero-reach, missing-combo, and unavailable EV observations unverified', () => {
    const zeroReach = sample(0, { reach: 0 });
    const missingCombo = sample(1);
    missingCombo.view.rows.pop();
    const strandedCombo = sample(2);
    Object.assign(strandedCombo.view.rows[1], { posteriorWeight: 0, actionEvBb: [null, null], policyEvBb: null });
    const result = assessDecisionCheck(request, [zeroReach, missingCombo, strandedCombo]);
    expect(result).toMatchObject({ status: 'unverified', maxActionEvDriftBb: null, maxFrequencyDrift: 0 });
    expect(result.reasons).toEqual(['zero-reach', 'missing-combo', 'zero-combo-reach', 'missing-action-ev']);
    expect(result.actions[1].values).toEqual([
      { evBb: -0.015, probability: 0.45 }, { evBb: null, probability: null }, { evBb: null, probability: 0.45 },
    ]);
  });

  it('aligns the same action IDs across reordered render rows', () => {
    const later = sample(1);
    later.view.actions.reverse();
    for (const row of later.view.rows) {
      row.actionEvBb.reverse();
      row.probabilities.reverse();
    }
    const result = assessDecisionCheck(request, [sample(0), later, sample(2)]);
    expect(result).toMatchObject({ status: 'within-tolerance', maxActionEvDriftBb: 0, maxFrequencyDrift: 0 });
  });

  it.each([
    ['game', (later: ReturnType<typeof sample>) => { later.snapshot.gameKey = 'e'.repeat(64); }],
    ['view strategy', (later: ReturnType<typeof sample>) => { later.view.strategyKey = 'e'.repeat(64); }],
    ['iteration', (later: ReturnType<typeof sample>) => { later.snapshot.iterations = 64; }],
    ['qualification', (later: ReturnType<typeof sample>) => { later.snapshot.quality.qualified = false; }],
    ['actor', (later: ReturnType<typeof sample>) => { later.view.state.toAct = 0; }],
    ['path', (later: ReturnType<typeof sample>) => { later.view.path = ['wager:2000']; }],
    ['board', (later: ReturnType<typeof sample>) => { later.view.state.board[0] = 1; }],
    ['modeled actions', (later: ReturnType<typeof sample>) => {
      later.view.actions[1] = { id: 'wager:6000', kind: 'raise', target: 6000, allIn: false };
    }],
    ['duplicate combo', (later: ReturnType<typeof sample>) => { later.view.rows.push(later.view.rows[1]); }],
    ['non-finite EV', (later: ReturnType<typeof sample>) => { later.view.rows[1].actionEvBb[1] = Infinity; }],
  ] as const)('rejects a mismatched %s sample', (_, mutate) => {
    const later = sample(1);
    mutate(later);
    expect(() => assessDecisionCheck(request, [sample(0), later, sample(2)])).toThrow('Invalid postflop data');
  });

  it('rejects malformed decision identities', () => {
    for (const invalid of [null, { ...request, comboKey: 1326 }, { ...request, actor: 2 }, { ...request, path: ['bet'] }]) {
      expect(() => validateDecisionCheckRequest(invalid)).toThrow('Invalid postflop data');
    }
  });
});
