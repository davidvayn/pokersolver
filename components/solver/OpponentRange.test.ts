import * as React from 'react';
import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it } from 'vitest';
import { buildDeepSetup } from '@/lib/postflop/deep-setup';
import { DeepSetup, DeepSetupSummary } from './DeepSetup';
import { opponentForm, opponentInput, type OpponentForm } from './OpponentRange';

(globalThis as typeof globalThis & { React: typeof React }).React = React;

const context = { depth: 200, line: 'threeBet', seat: 0 } as const;
const spot = { depth: 200, line: 'threeBet', support: 32, seed: 1, board: 'Ac Jd 7h' } as const;
const evidence = { depth: 200, decision: 'vsOpen', action: 'raise', taken: 80, opportunities: 200 } as const;

describe('opponent controls in the shared deep flop setup', () => {
  it('defaults to baseline, exposes optional reads and restores the loaded profile with the correct seat', () => {
    expect(opponentInput(context, opponentForm())).toBeUndefined();
    const loaded = buildDeepSetup({ ...spot, opponent: { seat: 0, evidence: { profile: 'lag' } } });
    const html = renderToStaticMarkup(React.createElement(DeepSetup, { loaded, build: async () => loaded, onLoad() {} }));
    expect(html).toContain('BB 3-bets facing 2.5 BB');
    expect(html).toContain('Loose-passive');
    expect(html).toContain('Import opponent history');
    expect(html).toMatch(/value="lag" selected/);
    expect(html).toMatch(/value="1" selected="">IP/);
    const summary = renderToStaticMarkup(React.createElement(DeepSetupSummary, { metadata: loaded.metadata }));
    expect(summary).toContain('Loose-aggressive');
    expect(summary).toContain('Applied');
    expect(loaded.metadata.adjustment?.status).toBe('wider');
  });

  it('only consults the selected depth, decision and action from the current file', () => {
    const form: OpponentForm = { ...opponentForm(), source: 'history', history: { name: 'a.json', rows: [evidence] } };
    expect(opponentInput(context, form)).toEqual({ seat: 0, evidence });
    for (const other of [{ depth: 100 }, { line: 'single' }, { seat: 1 }] as const) {
      expect(opponentInput({ ...context, ...other }, form)?.evidence).toMatchObject({ opportunities: 0, taken: 0 });
    }
    expect(() => opponentInput(context, { ...form, history: undefined })).toThrow(/history/);
    const result = buildDeepSetup({ ...spot, opponent: opponentInput(context, form) });
    const restored = opponentForm(result.metadata.adjustment);
    expect(restored.history).toBeUndefined();
    expect(opponentInput(context, restored)).toEqual({ seat: 0, evidence });
    expect(JSON.stringify(result)).not.toContain('a.json');
  });

  it('keeps manual observations separate from profiles and rejects missing counts', () => {
    const form: OpponentForm = { source: 'observed', taken: '80', opportunities: '200' };
    expect(opponentInput(context, form)).toEqual({ seat: 0, evidence });
    expect(() => opponentInput(context, { ...form, taken: '' })).toThrow(/counts/);
    expect(opponentInput(context, { ...form, source: 'loosePassive' })).toEqual({ seat: 0, evidence: { profile: 'loosePassive' } });
  });
});
