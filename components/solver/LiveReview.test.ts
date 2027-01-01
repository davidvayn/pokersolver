import * as React from 'react';
import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it } from 'vitest';
import { comboKey, parseBoard, parseCard } from '@/lib/cards';
import type { LiveFeedback, LiveFrame } from '@/lib/postflop/live-types';
import { testGame, testOptions, testSnapshot } from '@/lib/postflop/test-support';
import type { CoreAction } from '@/lib/postflop/types';
import type { DecisionCheckSource } from './DecisionCheck';
import { LiveReview } from './LiveReview';

(globalThis as typeof globalThis & { React: typeof React }).React = React;

const check: CoreAction = { id: 'check', kind: 'check', target: null, allIn: false };
const bet: CoreAction = { id: 'wager:2500', kind: 'bet', target: 2500, allIn: false };
const board = parseBoard('2c3d4h5s6c');

function key(first: string, second: string): number {
  return comboKey(parseCard(first), parseCard(second));
}

function render(patch: Partial<LiveFrame> = {}, decisionCheckSource?: DecisionCheckSource) {
  const frame: LiveFrame = {
    hero: 0,
    heroKey: key('As', 'Kh'),
    opponentKey: null,
    startPath: [],
    path: [],
    state: {
      board,
      potBeforeStreet: 4000,
      stacks: [10000, 10000],
      streetBets: [0, 0],
      toAct: 0,
      acted: [false, false],
      lastFullRaise: 1000,
      raises: 0,
      phase: 'decision',
      winner: null,
    },
    actions: [check, { id: 'wager:9750', kind: 'bet', target: 9750, allIn: false }],
    ranges: [[{ comboKey: key('As', 'Kh'), weight: 1 }], [{ comboKey: key('Ac', 'Kd'), weight: 1 }]],
    opponentRange: [{ comboKey: key('Qs', 'Jh'), weight: 0.25 }, { comboKey: key('Td', '9d'), weight: 0.75 }],
    feedback: [],
    settlement: null,
    ...patch,
  };
  return renderToStaticMarkup(React.createElement(LiveReview, { frame, unitsPerBb: 1000, decisionCheckSource }));
}

const missed: LiveFeedback = {
  path: ['check', 'check', 'card:15', 'check', 'check', 'card:16'],
  board,
  choice: check.id,
  actions: [
    { action: check, probability: 0.355, evBb: -0.1 },
    { action: bet, probability: 0.645, evBb: 2.75 },
  ],
  policyEvBb: 1.73825,
  bestEvBb: 2.75,
  lossBb: 2.85,
};

describe('LiveReview', () => {
  it('withholds a pending decision’s mix and EV while showing the conditioned opponent range', () => {
    const html = render();
    expect(html).toContain('Your EV and the solver’s action mix will appear after you act.');
    expect(html).not.toContain('9.75bb');
    expect(html).not.toContain('Modeled actions for the reviewed decision');
    expect(html).toContain('Opponent vs. you');
    expect(html).toContain('OOP (you)');
    expect(html).toContain('Filter combos');
    expect(html).toContain('Q of spades, J of hearts');
    expect(html).toContain('25%');
    expect(html).toContain('75%');
    expect(html.indexOf('T of diamonds, 9 of diamonds')).toBeLessThan(html.indexOf('Q of spades, J of hearts'));
    expect(html).not.toContain('A of clubs, K of diamonds');
  });

  it('shows the last choice, alternatives, gap and board with older decisions available', () => {
    const html = render({ feedback: [
      { ...missed, path: [], board: board.slice(0, 3), choice: bet.id },
      missed,
    ] });
    expect(html).toContain('1. Flop · Bet to 2.5bb');
    expect(html).toContain('2. River · Check (latest)');
    expect(html).toContain('River decision');
    expect(html).toContain('2 of clubs, 3 of diamonds, 4 of hearts, 5 of spades, 6 of clubs');
    expect(html).toContain('−0.10 bb');
    expect(html).toContain('+2.75 bb');
    expect(html).toContain('2.85 bb');
    expect(html).toContain('35.5%');
    expect(html).toContain('64.5%');
    expect(html).toContain('stack behind at the study root');
    expect(html).not.toContain('9.75bb');
  });

  it('preserves a known EV and mix when an alternative is unavailable, and displays zero reach', () => {
    const html = render({
      feedback: [{
        ...missed,
        actions: [missed.actions[0], { ...missed.actions[1], evBb: null }],
        policyEvBb: null,
        bestEvBb: null,
        lossBb: null,
      }],
      ranges: [[], []],
      opponentRange: [],
    });
    expect(html).toContain('−0.10 bb');
    expect(html).toContain('Unavailable');
    expect(html).toContain('64.5%');
    expect(html).not.toContain('2.85 bb');
    expect(html).toContain('No combos have positive reach on this line.');
    expect(html).not.toContain('Exact combos sorted by normalized weight');
  });

  it('offers an opt-in check only for a played hero decision', () => {
    const game = testGame(board);
    const source = { game, snapshot: testSnapshot(game), options: testOptions, retainedMemoryBytes: 1024 };
    expect(render({}, source)).not.toContain('Check decision convergence');
    const html = render({ feedback: [missed] }, source);
    expect(html).toContain('Decision check · As Kh');
    expect(html).toContain('Check decision convergence');
    expect(html).not.toContain('Preparing the decision check');
  });
});
