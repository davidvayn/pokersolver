import * as React from 'react';
import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it } from 'vitest';
import { buildDeepSetup, type DeepSetupResult } from '@/lib/postflop/deep-setup';
import { DeepBettingPreview, DeepSetup } from './DeepSetup';

(globalThis as typeof globalThis & { React: typeof React }).React = React;

const compact = buildDeepSetup({ depth: 200, line: 'single', board: 'Ac Jd 7h' });

function renderSetup(inline: boolean, loaded?: DeepSetupResult) {
  return renderToStaticMarkup(React.createElement(DeepSetup, {
    inline, loaded, build: async () => { throw new Error('Unexpected worker request'); }, onLoad() {},
  }));
}

describe('deep flop betting menu', () => {
  it.each([true, false])('defaults to adaptive and restores the loaded choice (inline: %s)', (inline) => {
    const fresh = renderSetup(inline);
    expect(fresh).toMatch(/Betting menu<select[^>]+><option value="adaptive" selected="">Adaptive \+ raises/);
    expect(fresh).toContain('4 GB of working memory');
    expect(fresh).toContain('≤0.5% of the starting pot');
    expect(fresh).toContain('full expanded tree for the selected sizes');
    expect(fresh).not.toMatch(/experimental|learned warm start|history and range model/i);
    expect(renderSetup(inline, compact)).toMatch(/<option value="compact" selected="">Compact/);
    expect(renderSetup(inline, { ...compact, metadata: { ...compact.metadata, expanded: true } }))
      .toMatch(/<option value="adaptive" selected="">Adaptive/);
  });

  it('shows configured seat-specific fractions and explicit jams with no later raises', () => {
    const game = structuredClone(compact.game);
    const [flop, turn, river] = game.betting.streets;
    const jam = { kind: 'to', chips: Math.min(...game.stacks) } as const;
    flop.bets[0].push({ kind: 'pot', basisPoints: 15_000 }, jam);
    flop.bets[1].push({ kind: 'pot', basisPoints: 12_500 }, jam);
    flop.raises[0].push({ kind: 'pot', basisPoints: 3333 }, jam);
    flop.raises[1].push(jam);
    for (const street of [turn, river]) {
      for (const bets of street.bets) bets.push(jam);
    }
    game.betting.maxRaises = 1;
    game.betting.includeAllIn = false;
    const html = renderToStaticMarkup(React.createElement(DeepBettingPreview, { game }));
    expect(html).toMatch(/OOP \(BB\).*IP \(BTN\).*Flop.*Bet 33%, 150%, All-in.*Raise 33\.33%, All-in.*Bet 33%, 125%, All-in.*Raise All-in/);
    expect(html).toMatch(/Turn.*Bet 50%, All-in.*River.*Bet 75%, All-in/);
    expect(html).toContain('Up to 1 raise per street where offered.');
    expect(html).toContain('Turn and river have no raises.');
  });

  it('distinguishes implicit later-street all-in raises from the compact tree', () => {
    const original = renderToStaticMarkup(React.createElement(DeepBettingPreview, { game: compact.game }));
    expect(original).toContain('Zero raises.');
    expect(original).toContain('All-in bets appear where legal.');
    const game = structuredClone(compact.game);
    game.betting.maxRaises = 1;
    const expanded = renderToStaticMarkup(React.createElement(DeepBettingPreview, { game }));
    expect(expanded).toContain('All-in bets and raises appear where legal.');
    expect(expanded).toContain('Turn and river raises are all-in only.');
  });
});
