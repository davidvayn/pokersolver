import { createElement } from 'react';
import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it, vi } from 'vitest';
import { comboKey, parseBoard, parseCard } from '@/lib/cards';
import type { LiveFrame } from '@/lib/postflop/live-types';
import { LiveTable } from './LiveTable';

const opponentKey = comboKey(parseCard('Tc'), parseCard('9c'));
const board = parseBoard('As Qh 2d 8c');
const startPath = ['check', 'check', `card:${board[3]}`];
const frame: LiveFrame = {
  hero: 1,
  heroKey: comboKey(parseCard('Ad'), parseCard('Kd')),
  opponentKey: null,
  startPath,
  path: [...startPath, 'wager:500'],
  state: {
    board, potBeforeStreet: 1600, stacks: [3100, 3600], streetBets: [500, 0],
    toAct: 1, acted: [true, false], lastFullRaise: 500, raises: 0, phase: 'decision', winner: null,
  },
  actions: [
    { id: 'fold', kind: 'fold', target: null, allIn: false },
    { id: 'call', kind: 'call', target: null, allIn: false },
    { id: 'wager:1000', kind: 'raise', target: 1000, allIn: false },
    { id: 'wager:3600', kind: 'raise', target: 3600, allIn: true },
  ],
  ranges: [[], []],
  opponentRange: [],
  feedback: [],
  settlement: null,
};

function render(value = frame, busy = false) {
  return renderToStaticMarkup(createElement(LiveTable, {
    frame: value, unitsPerBb: 200, busy, onAction: vi.fn(),
  }));
}

describe('LiveTable', () => {
  it('renders the public state, the hero hand, and every modeled choice with its amount', () => {
    const html = render();
    expect(html).toContain('aria-label="You, IP"');
    expect(html).toContain('aria-label="Opponent, OOP"');
    expect(html).toContain('Your hand, Ace of diamonds, King of diamonds');
    expect(html).toContain('Opponent hand, Two face-down cards');
    expect(html).toContain('Turn board, Ace of spades, Queen of hearts, 2 of diamonds, 8 of clubs');
    expect(html).toMatch(/>Pot<\/span><strong[^>]*>10\.5 bb/);
    expect(html).toMatch(/>Stack<\/dt><dd[^>]*>15\.5 bb/);
    expect(html).toMatch(/>Street wager<\/dt><dd[^>]*>2\.5 bb/);
    expect(html).toMatch(/role="status"[^>]*>Your turn/);
    expect(html).toContain('aria-label="Legal actions"');
    expect(html).toMatch(/<button[^>]*>Fold<\/button>/);
    expect(html).toMatch(/<button[^>]*>Call 2\.5bb<\/button>/);
    expect(html).toMatch(/<button[^>]*>Raise to 5bb<\/button>/);
    expect(html).toMatch(/<button[^>]*>All-in 18bb<\/button>/);
    expect(html).toContain('role="list" aria-label="Study line"');
    expect(html).toContain('Turn 8c');
    expect(html).toContain('role="list" aria-label="This hand"');
    expect(html).toContain('Wager to 2.5 bb');
  });

  it('disables actions while advancing and renders no legal controls for the opponent', () => {
    expect(render(frame, true)).toMatch(/<button[^>]*disabled=""[^>]*>Call 2\.5bb<\/button>/);
    const opponentTurn = render({ ...frame, state: { ...frame.state, toAct: 0 } });
    expect(opponentTurn).toContain('Opponent to act');
    expect(opponentTurn).not.toContain('aria-label="Legal actions"');
  });

  it('keeps the opponent face down after a fold and excludes uncalled chips from the final pot', () => {
    const html = render({
      ...frame,
      opponentKey,
      path: [...frame.path, 'fold'],
      state: { ...frame.state, toAct: null, phase: 'fold', winner: 0 },
      settlement: { winner: 0, netChips: [1600, 0] },
    });
    expect(html).toContain('You fold. Opponent wins.');
    expect(html).toContain('Opponent hand, Two face-down cards');
    expect(html).not.toContain('Ten of clubs');
    expect(html).toMatch(/>Final pot<\/span><strong[^>]*>8 bb/);
    expect(html).toContain('Stack before payout');
    expect(html).toContain('Net from study root');
    expect(html).toMatch(/Opponent · OOP<\/dt><dd[^>]*>\+8 bb/);
    expect(html).not.toContain('<button');
  });

  it('shows both hands at showdown and labels a split and both net amounts', () => {
    const splitBoard = parseBoard('As Ks Qs Js Ts');
    const splitStart = ['check', 'check', `card:${splitBoard[3]}`];
    const html = render({
      ...frame,
      opponentKey,
      startPath: splitStart,
      path: [...splitStart, 'wager:500', 'call', `card:${splitBoard[4]}`, 'check', 'check'],
      state: {
        ...frame.state, board: splitBoard, potBeforeStreet: 2600, stacks: [3100, 3100],
        streetBets: [0, 0], toAct: null, phase: 'showdown',
      },
      settlement: { winner: null, netChips: [800, 800] },
    });
    expect(html).toContain('Split pot at showdown');
    expect(html).toContain('Opponent hand, Ten of clubs, 9 of clubs');
    expect(html).toContain('River Ts');
    expect(html).toMatch(/You · IP<\/dt><dd[^>]*>\+4 bb/);
    expect(html).toMatch(/Opponent · OOP<\/dt><dd[^>]*>\+4 bb/);
  });
});
