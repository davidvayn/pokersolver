import * as React from 'react';
import { renderToStaticMarkup } from 'react-dom/server';
import { expect, it } from 'vitest';
import { PostflopStudy } from '@/lib/postflop/session';
import { testGame, testSnapshot, testView } from '@/lib/postflop/test-support';
import { LiveTrainer } from './LiveTrainer';

(globalThis as typeof globalThis & { React: typeof React }).React = React;

it('preselects the imported IP combo when OOP acts first', () => {
  const study = new PostflopStudy();
  const game = testGame();
  const state = { ...study.getSnapshot(), snapshot: testSnapshot(game), view: testView(game) };
  const { comboKey } = game.ranges[1][0];
  const html = renderToStaticMarkup(React.createElement(LiveTrainer, {
    study, state, initialHero: { seat: 1, comboKey },
  }));
  expect(html).toMatch(/<button[^>]*aria-pressed="true"[^>]*>IP<\/button>/);
  expect(html).toContain(`<option value="${comboKey}" selected="">Ks Kh</option>`);
  expect(html).toContain('conditioned on your cards. The solver acts first.');
});
