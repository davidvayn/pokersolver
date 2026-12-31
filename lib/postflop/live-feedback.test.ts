import { describe, expect, it } from 'vitest';
import { comboKey } from '@/lib/cards';
import { gradeLiveAction } from './live-feedback';
import { testGame, testView } from './test-support';
import type { RiverView } from './types';

const heroKey = comboKey(50, 51);

function decision(): RiverView {
  const view = testView(testGame([0, 5, 10, 23]), ['check', 'check', 'card:1']);
  view.actions.push(
    { id: 'wager:500', kind: 'bet', target: 500, allIn: false },
    { id: 'wager:1000', kind: 'bet', target: 1000, allIn: false },
  );
  view.rows = [
    { comboKey: comboKey(48, 49), posteriorWeight: 0.9, probabilities: [1, 0, 0], actionEvBb: [10, 0, -5], policyEvBb: 10 },
    { comboKey: heroKey, posteriorWeight: 0.1, probabilities: [0.75, 0.25, 0], actionEvBb: [-2, 4, 4], policyEvBb: -0.5 },
  ];
  return view;
}

describe('live postflop action feedback', () => {
  it('uses the exact combo and ordered actions at the decision before the move', () => {
    const view = decision();
    expect(gradeLiveAction(view, 0, heroKey, 'check')).toEqual({
      path: ['check', 'check', 'card:1'],
      board: [0, 5, 10, 23, 1],
      choice: 'check',
      actions: [
        { action: view.actions[0], probability: 0.75, evBb: -2 },
        { action: view.actions[1], probability: 0.25, evBb: 4 },
        { action: view.actions[2], probability: 0, evBb: 4 },
      ],
      policyEvBb: -0.5,
      bestEvBb: 4,
      lossBb: 6,
    });
  });

  it('gives equal EV loss to tied actions regardless of frequency', () => {
    const view = decision();
    expect(gradeLiveAction(view, 0, heroKey, 'wager:500').lossBb).toBe(0);
    expect(gradeLiveAction(view, 0, heroKey, 'wager:1000').lossBb).toBe(0);
  });

  it('includes a zero-frequency legal action when finding the best modeled EV', () => {
    const view = decision();
    view.rows[1].actionEvBb[2] = 5;
    expect(gradeLiveAction(view, 0, heroKey, 'wager:500')).toMatchObject({ bestEvBb: 5, lossBb: 1 });
  });

  it('preserves unavailable conditional EVs and retains the policy frequencies', () => {
    const view = decision();
    view.rows[1].posteriorWeight = 0;
    view.rows[1].actionEvBb = [null, null, null];
    view.rows[1].policyEvBb = null;
    const feedback = gradeLiveAction(view, 0, heroKey, 'check');
    expect(feedback).toMatchObject({ bestEvBb: null, lossBb: null, policyEvBb: null });
    expect(feedback.actions.map(row => [row.probability, row.evBb])).toEqual([[0.75, null], [0.25, null], [0, null]]);
  });

  it('can grade a combo with zero own reach when the solver provides conditional EVs', () => {
    const view = decision();
    view.rows[1].posteriorWeight = 0;
    expect(gradeLiveAction(view, 0, heroKey, 'check').lossBb).toBe(6);
  });

  it('rejects the wrong actor, a chance node, an off-tree choice and a missing combo', () => {
    const view = decision();
    expect(() => gradeLiveAction(view, 1, heroKey, 'check')).toThrow('actor');
    expect(() => gradeLiveAction(testView(testGame([0, 5, 10]), ['check', 'check']), 0, heroKey, 'check')).toThrow('actor');
    expect(() => gradeLiveAction(view, 0, heroKey, 'wager:400')).toThrow('action');
    expect(() => gradeLiveAction(view, 0, comboKey(40, 41), 'check')).toThrow('combo');
  });

  it('rejects ambiguous rows and action IDs', () => {
    const view = decision();
    view.rows.push(view.rows[1]);
    expect(() => gradeLiveAction(view, 0, heroKey, 'check')).toThrow('combo');
    view.actions.push(view.actions[0]);
    expect(() => gradeLiveAction(view, 0, heroKey, 'check')).toThrow('actions');
  });

  it.each([[0.75, 0.25], [0.5, 0.25, 0], [0.8, 0.3, -0.1], [NaN, 0, 1]])('rejects invalid action frequencies %j', (...probabilities) => {
    const view = decision();
    view.rows[1].probabilities = probabilities;
    expect(() => gradeLiveAction(view, 0, heroKey, 'check')).toThrow('probabilities');
  });

  it('rejects nonfinite or misaligned EVs', () => {
    const view = decision();
    view.rows[1].actionEvBb[1] = Infinity;
    expect(() => gradeLiveAction(view, 0, heroKey, 'check')).toThrow('EVs');
    view.rows[1].actionEvBb = [4, 5];
    expect(() => gradeLiveAction(view, 0, heroKey, 'check')).toThrow('EVs');
  });
});
