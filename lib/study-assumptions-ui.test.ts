import * as React from 'react';
import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it } from 'vitest';
import { PreflopWorkspace } from '@/app/preflop/PreflopWorkspace';
import { SolverStudyWorkspace } from '@/components/solver/SolverStudyWorkspace';
import { RiverWorkspace } from '@/components/solver/RiverWorkspace';
import { CURATED_SCENARIOS, SOLVED_SCENARIOS } from '@/data/preflop/catalog';
import { TABLE_FORMATS } from '@/lib/positions';

const noop = () => undefined;

describe('study areas keep their own rake assumptions', () => {
  it.each([
    [CURATED_SCENARIOS[0], 'Curated reference', 'Rake assumptions not verified'],
    [SOLVED_SCENARIOS[0], 'Home game', 'Rake-free push/fold charts'],
  ] as const)('shows the actual provenance for %s', (scenario, label, economics) => {
    (globalThis as typeof globalThis & { React: typeof React }).React = React;
    const html = renderToStaticMarkup(React.createElement(PreflopWorkspace, {
      format: TABLE_FORMATS.find((format) => format.seats === 2)!,
      hero: 'BTN', villain: 'BB', scenarios: [scenario], scenario,
      available: scenario.charts, active: scenario.charts[0], strategy: {}, summary: [],
      onFormat: noop, onMatchup: noop, onScenario: noop, onChart: noop,
    }));
    expect(html).toContain(label);
    expect(html).toContain(economics);
    expect(html).toContain('Not an NL25-trained policy');
    expect(html).toContain('Online practice settings do not change these charts');
  });

  it('labels the preserved full-hand study as rake-free and multi-street', () => {
    (globalThis as typeof globalThis & { React: typeof React }).React = React;
    const html = renderToStaticMarkup(React.createElement(SolverStudyWorkspace));
    expect(html).toContain('Home game');
    expect(html).toContain('rake-free multi-street engine shared with Practice');
    expect(html).toContain('Only installed policy depths are available');
    expect(html).toContain('50bb and 100bb are unavailable');
    expect(html).toContain('exploitability has not passed');
    expect(html).toContain('EVs are approximate and low-confidence');
  });

  it('labels the independent general solver without substituting old-policy results', () => {
    (globalThis as typeof globalThis & { React: typeof React }).React = React;
    const html = renderToStaticMarkup(React.createElement(RiverWorkspace));
    expect(html).toContain('complete configured game through river');
    expect(html).toContain('rake-free');
    expect(html).toContain('browser-local');
    expect(html).not.toContain('single-street all-in-equity');
    expect(html).not.toContain('hu-20bb-v102');
  });
});
