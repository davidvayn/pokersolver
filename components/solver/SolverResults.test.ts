import * as React from 'react';
import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it } from 'vitest';
import { ComboInspector } from '@/components/solver/ComboInspector';
import { StrategyView } from '@/components/solver/SolverResults';
import { comboKey, parseBoard, parseCard } from '@/lib/cards';
import { riverStrategy } from '@/lib/postflop/study';
import { testGame, testSnapshot, testOptions, testView } from '@/lib/postflop/test-support';
import type { NodeStrategy } from '@/lib/solver/strategy';

describe('StrategyView hand inspection', () => {
  it('retains a neutral combo pane for a completed negligible-reach line without invented values', () => {
    (globalThis as typeof globalThis & { React: typeof React }).React = React;
    const html = renderToStaticMarkup(React.createElement(StrategyView, {
      node: { title: 'IP', actions: ['Fold', 'Call'], rows: [] }, completed: true,
    }));
    expect(html).toContain('data-solver-combo-inspector');
    expect(html).toContain('No supported combo values');
    expect(html).not.toContain('aria-pressed="true"');
  });

  it('keeps the matrix and combo cards visible, with all selections cleared, at line completion', () => {
    (globalThis as typeof globalThis & { React: typeof React }).React = React;
    const node: NodeStrategy = {
      title: 'IP — facing a bet', actions: ['Fold', 'Call'],
      rows: [{ class: 'AKs', combos: 4, actions: [
        { action: 'Fold', freq: 0.2, ev: 2.1 },
        { action: 'Call', freq: 0.8, ev: 2.1 },
      ] }],
    };
    const html = renderToStaticMarkup(React.createElement(StrategyView, { node, completed: true }));
    expect(html).toContain('title="AKs');
    expect(html).toContain('Last decision · IP — facing a bet');
    expect(html).toContain('data-solver-combo-inspector');
    expect(html).toContain('data-deselected="true"');
    expect(html).toContain('Last viewed');
    expect(html).not.toContain('aria-pressed="true"');
    expect(html).toContain('Select a hand to inspect its mix');
  });

  it('keeps the matrix and settings while hiding stale results during a solve', () => {
    (globalThis as typeof globalThis & { React: typeof React }).React = React;
    const node: NodeStrategy = {
      title: 'OOP — first to act',
      actions: ['Check'],
      rows: [
        {
          class: 'AA',
          combos: 6,
          actions: [{ action: 'Check', freq: 1, ev: 9.25 }],
        },
      ],
    };
    const html = renderToStaticMarkup(
      React.createElement(StrategyView, {
        node,
        pending: true,
        settings: React.createElement(
          'section',
          { 'aria-label': 'Solver settings' },
          'Board Qh 7s 2c'
        ),
      })
    );

    expect(html).toContain('Board Qh 7s 2c');
    expect(html).toContain('title="AA"');
    expect(html).toContain('title="AKs"');
    expect(html).toContain('aria-busy="true"');
    expect(html).not.toContain('9.25');
    expect(html).not.toContain('data-solver-combo-inspector');
    expect(html).not.toContain('data-solver-hand-mix');
  });

  it('renders clickable grid cells with the complete action mix in their accessible description', () => {
    (globalThis as typeof globalThis & { React: typeof React }).React = React;
    const node: NodeStrategy = {
      title: 'OOP — first to act',
      actions: ['Check', 'Bet 33%', 'Bet 75%'],
      rows: [
        {
          class: 'AA',
          combos: 1,
          actions: [
            { action: 'Check', freq: 0.6, ev: 1.24 },
            { action: 'Bet 33%', freq: 0.3996, ev: 1.24 },
            { action: 'Bet 75%', freq: 0.0004, ev: 1.24 },
          ],
        },
      ],
    };

    const html = renderToStaticMarkup(
      React.createElement(StrategyView, { node })
    );

    expect(html).toContain('data-solver-combo-inspector');
    expect(html).toContain('Combination details for Pocket Aces');
    expect(html).toContain('aria-pressed="true"');
    expect(html).toContain('aria-pressed="false"');
    expect(html).toContain('Check 60%');
    expect(html).toContain('Bet 33% 40%');
    expect(html).toContain('Bet 75% &lt;0.1%');
    expect(html).toContain('hand-class EV 1.24bb');
  });

  it('uses board-unblocked range weight for fill and chooses the hand with the most reach', () => {
    const board = parseBoard('Ac Jd 7h 5s 4d');
    const view = testView(testGame(board));
    const row = view.rows[0];
    view.rows = [
      { ...row, comboKey: comboKey(parseCard('As'), parseCard('2s')), posteriorWeight: 0.000003 },
      { ...row, comboKey: comboKey(parseCard('Ks'), parseCard('Kh')), posteriorWeight: 0.5 },
      { ...row, comboKey: comboKey(parseCard('Kc'), parseCard('Kd')), posteriorWeight: 0.499997 },
    ];
    const node = riverStrategy(view);
    const html = renderToStaticMarkup(React.createElement(StrategyView, { node, board }));

    expect(html).toContain('aria-pressed="true" aria-label="KK - Check 100%');
    const rareCell = html.match(/<button[^>]*aria-label="A2s - [^"]*"[^>]*>.*?<\/button>/)?.[0];
    expect(rareCell).toContain('Check 100%');
    expect(rareCell).toContain('range weight 2.00e-4%, 3.00e-4% of range');
    expect(Number(rareCell?.match(/style="width:([^%]+)%/)?.[1])).toBeCloseTo(0.0002, 12);

    const rareRow = node.rows.find((candidate) => candidate.class === 'A2s');
    const comboHtml = renderToStaticMarkup(React.createElement(ComboInspector, {
      label: 'A2s', row: rareRow, board, colors: { Check: 'blue' },
    }));
    expect(comboHtml).toContain('Check 100%');
    expect(comboHtml).toContain('relative weight 6.00e-4%, 3.00e-4% of range');
    expect(comboHtml).toContain('1 blocked');
    expect(comboHtml).toContain('Blocked by board');
    expect(Number(comboHtml.match(/style="width:([^%]+)%/)?.[1])).toBeCloseTo(0.0006, 12);
  });

  it('hatches only range weight assigned to hidden sizes in the compact view', () => {
    const actions = [
      { action: 'Check', freq: 0.3, ev: null },
      { action: 'Bet to 1bb', freq: 0.2, ev: null },
      { action: 'Bet to 2bb', freq: 0.5, ev: null },
    ];
    const node: NodeStrategy = {
      title: 'OOP', actions: actions.map(({ action }) => action),
      rows: [{ class: 'AA', combos: 0.5, posteriorWeight: 0.1, actions,
        combos_data: [{ card0: parseCard('As'), card1: parseCard('Ah'), weight: 0.5,
          posteriorWeight: 0.1, actions, ev: null, equity: null }],
      }],
    };
    const html = renderToStaticMarkup(React.createElement(StrategyView, {
      node, board: parseBoard('Ac Ad 7h'), compactActions: true,
    }));
    expect(html).toContain('Check 30%, Bet 2 50%, Other sizes 20%, range weight 50%, 10% of range');
    expect(html).toContain('width:10%;background:var(--solver-hidden-size-fill)');
    expect(html).toContain('width:25%;background:#f59e0b');
  });

  it('renders ComboInspector with individual suited combinations and board blockers', async () => {
    const { ComboInspector } =
      await import('@/components/solver/ComboInspector');
    const { parseBoard } = await import('@/lib/cards');

    const html = renderToStaticMarkup(
      React.createElement(ComboInspector, {
        label: 'AKs',
        row: {
          class: 'AKs',
          combos: 3,
          actions: [
            { action: 'Check', freq: 0.3, ev: 2.1 },
            { action: 'Bet 75%', freq: 0.7, ev: 2.1 },
          ],
        },
        board: parseBoard('Ah 7s 2c'),
        colors: { Check: '#3b82f6', 'Bet 75%': '#f59e0b' },
        showMetrics: true,
      })
    );

    expect(html).toContain('AKs');
    expect(html).toContain('Ace-King Suited');
    expect(html).toContain('Suited');
    expect(html).toContain('3.0 / 4 combos');
    expect(html).toContain('1 blocked');
    expect(html).toContain('Blocked by board');
    expect(html).toContain('data-solver-combo-inspector');
  });

  it('renders ComboInspector with 12 combinations for offsuit hands', async () => {
    const { ComboInspector } =
      await import('@/components/solver/ComboInspector');
    const { parseBoard, parseCard } = await import('@/lib/cards');

    const html = renderToStaticMarkup(
      React.createElement(ComboInspector, {
        label: 'AKo',
        row: {
          class: 'AKo',
          combos: 12,
          actions: [{ action: 'Check', freq: 1.0, ev: 1.5 }],
          combos_data: [
            {
              card0: parseCard('As'),
              card1: parseCard('Kh'),
              weight: 1.0,
              actions: [
                { action: 'Check', freq: 0.2, ev: 3.1 },
                { action: 'Bet 75%', freq: 0.8, ev: 3.1 },
              ],
              ev: 3.1,
              equity: 0.72,
            },
          ],
        },
        board: parseBoard('Qd 7c 2s'),
        colors: { Check: '#3b82f6', 'Bet 75%': '#f59e0b' },
        showMetrics: true,
      })
    );

    expect(html).toContain('AKo');
    expect(html).toContain('Ace-King Offsuit');
    expect(html).toContain('Offsuit');
    expect(html).toContain('+3.10bb');
    expect(html).toContain('72%');
  });

  it('makes supported exact postflop combos selectable for an on-demand check', () => {
    const game = testGame();
    const view = testView(game);
    const source = { game, snapshot: testSnapshot(game), options: testOptions, retainedMemoryBytes: 1024 };
    const props = { node: riverStrategy(view), decisionCheckSource: source, decisionView: view };
    const html = renderToStaticMarkup(React.createElement(StrategyView, props));
    expect(html).toContain('Select an exact combo for a decision check');
    expect(html.match(/<button[^>]+aria-label="Select A of /g)).toHaveLength(1);
    expect(html).not.toContain('Check decision convergence');
    const pending = renderToStaticMarkup(React.createElement(StrategyView, { ...props, pending: true }));
    expect(pending).not.toContain('Select an exact combo for a decision check');
  });
});
