import * as React from 'react';
import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it } from 'vitest';
import { comboKey, parseCard } from '@/lib/cards';
import type { DecisionCheck } from '@/lib/postflop/decision-check';
import { testGame, testOptions, testSnapshot, testView } from '@/lib/postflop/test-support';
import { DecisionCheckResults, SolverComboDecisionCheck } from './DecisionCheck';

(globalThis as typeof globalThis & { React: typeof React }).React = React;

describe('Decision check display', () => {
  it('uses the selected positive-reach combo from the current frozen view', () => {
    const game = testGame();
    const view = testView(game);
    const source = { game, snapshot: testSnapshot(game), options: testOptions, retainedMemoryBytes: 1024 };
    const render = (props: Partial<React.ComponentProps<typeof SolverComboDecisionCheck>> = {}) =>
      renderToStaticMarkup(React.createElement(SolverComboDecisionCheck, { source, view, comboKey: view.rows[0].comboKey, ...props }));
    expect(render()).toContain('Decision check · As Ah');
    expect(render()).toContain('Check decision convergence');
    expect(render()).not.toContain('Allow 4 GB');
    expect(render({ comboKey: comboKey(parseCard('Ks'), parseCard('Kh')) })).toBe('');
    expect(render({ view: { ...view, strategyKey: 'e'.repeat(64) } })).toBe('');
  });

  it('keeps the study available without offering a replay that cannot fit', () => {
    const game = testGame([0, 5, 10]);
    const view = testView(game);
    const options = { ...testOptions, memoryBudgetBytes: 4_000_000_000 };
    const snapshot = { ...testSnapshot(game, options), estimatedPeakBytes: 3_600_000_000 };
    const source = { game, snapshot, options, retainedMemoryBytes: 3_000_000_000 };
    const html = renderToStaticMarkup(React.createElement(SolverComboDecisionCheck, { source, view, comboKey: view.rows[0].comboKey }));
    expect(html).toContain('Local convergence is unverified');
    expect(html).not.toContain('<button');
  });

  it('asks for replay-only memory approval when the wide flop will exceed the study budget', () => {
    const game = testGame([0, 5, 10]);
    game.ranges[1] = Array.from({ length: 512 }, (_, comboKey) => ({ comboKey, weight: 1 }));
    const view = testView(game);
    const options = { ...testOptions, memoryBudgetBytes: 2 * 1024 ** 3 };
    const snapshot = { ...testSnapshot(game, options), estimatedPeakBytes: 1_500_000_000 };
    const source = { game, snapshot, options, retainedMemoryBytes: 1_400_000_000 };
    const html = renderToStaticMarkup(React.createElement(SolverComboDecisionCheck, { source, view, comboKey: view.rows[0].comboKey }));
    expect(html).toContain('Allow 4 GB and check convergence');
    expect(html).toContain('combined working memory on your device for the replay and the frozen study');
    expect(html).toContain('up to five minutes');
  });

  it('shows action changes, the played-action gap and insufficient evidence', () => {
    const result: DecisionCheck = {
      request: { path: ['wager:3000'], actor: 1, comboKey: comboKey(parseCard('Ks'), parseCard('7c')) },
      gameKey: 'a'.repeat(64), status: 'outside-tolerance', reasons: ['frequency-drift', 'insufficient-checkpoints'],
      checkpoints: [
        { strategyKey: 'b'.repeat(64), iterations: 64, nashConvBb: 0.02, reachProbability: 0.1,
          chanceAdjustedReach: 0.1, comboWeight: 0.1, localRegretBb: 0.1 },
        { strategyKey: 'c'.repeat(64), iterations: 96, nashConvBb: 0.015, reachProbability: 0.1,
          chanceAdjustedReach: 0.1, comboWeight: 0.1, localRegretBb: 0.25 },
      ],
      actions: [
        { actionId: 'fold', values: [{ evBb: 0, probability: 0.5 }, { evBb: 0, probability: 0.75 }],
          evDriftBb: 0, frequencyDrift: 0.25 },
        { actionId: 'call', values: [{ evBb: -0.2, probability: 0.5 }, { evBb: -1, probability: 0.25 }],
          evDriftBb: 0.8, frequencyDrift: 0.25 },
      ],
      maxActionEvDriftBb: 0.8, maxFrequencyDrift: 0.25, maxLocalRegretBb: 0.25,
    };
    const html = renderToStaticMarkup(React.createElement(DecisionCheckResults, {
      result, labels: { fold: 'Fold', call: 'Call' }, chosenActionId: 'call',
    }));
    expect(html).toContain('Too few qualified checkpoints for comparison');
    expect(html).toContain('0.800 bb');
    expect(html).toContain('25.00 pp');
    expect(html).toContain('You played');
    expect(html).toContain('−0.200 bb');
    expect(html).toContain('EV gap for your choice');
    expect(html).toContain('0.200 bb → 1.000 bb');
    expect(html).toContain('Original · 64 updates');
  });
});
