import * as React from 'react';
import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it } from 'vitest';
import { parseBoard } from '@/lib/cards';
import { initialRiverDraft, riverGame } from '@/lib/postflop/study';
import { RangePreview } from './RangePreview';
import { DeepSetup } from './DeepSetup';

(globalThis as typeof globalThis & { React: typeof React }).React = React;

describe('starting ranges', () => {
  it('shows literal weights per unblocked hand class before solving', () => {
    const game = riverGame({ ...initialRiverDraft, board: parseBoard('Ac Jd 7h 4s 2c'), oopRange: 'AA:0.5', ipRange: 'AdKd:0.4,AcKc' });
    const html = renderToStaticMarkup(React.createElement(RangePreview, { game }));
    expect(html).toContain('AA - 1.5 of 3 weighted combos');
    expect(html).toContain('AKs - 0.4 of 3 weighted combos');
    expect(html).toContain('1 combo · 0.4 weighted');
  });
  it('lets Solver start from the preflop toolbar in a single action', () => {
    const html = renderToStaticMarkup(React.createElement(DeepSetup, {
      inline: true, build: () => { throw new Error('Unexpected worker request'); }, onLoad() {},
    }));
    for (const name of ['Starting flop', 'Opponent range', 'Solve flop', 'Solve and play', 'Load ranges']) expect(html).toContain(name);
    expect(html).not.toContain('Load deep flop');
  });
});
