import { readFileSync } from 'node:fs';
import { createElement } from 'react';
import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it, vi } from 'vitest';
import { LivePractice } from './LivePractice';
import { decodeSolverPlan } from '@/lib/postflop/backend';
import {
  LIVE_PRACTICE_EXAMPLES,
  LIVE_PRACTICE_MEMORY_BYTES,
  LIVE_PRACTICE_TARGET,
} from '@/lib/postflop/live-examples';
import * as wasm from '@/lib/postflop/pkg/postflop_core.js';
import { configuredStudyGame } from '@/lib/postflop/study';
import type { CoreReply } from '@/lib/postflop/types';

describe('live practice setup', () => {
  it('shows the default weighted flop and Standard quality before starting a worker', () => {
    const worker = vi.fn(() => { throw new Error('Unexpected solver worker'); });
    vi.stubGlobal('Worker', worker);
    try {
      const html = renderToStaticMarkup(createElement(LivePractice));
      for (const label of ['13 BB flop', '25 BB turn', '18 BB river', '100 BB flop', 'A of spades',
        '9 of diamonds', '2 of clubs', 'AhKh,9s9c:0.5,6s5s:0.2', 'Standard · 0.5% of starting pot',
        'OOP weighted range', 'IP weighted range', 'Solve spot']) {
        expect(html).toContain(label);
      }
      expect(html).toMatch(/aria-pressed="true"[^>]*><span[^>]*>13 BB flop/);
      expect(html).toContain('href="/solver"');
      expect(html).not.toContain('Qualified strategy');
      expect(worker).not.toHaveBeenCalled();
    } finally {
      vi.unstubAllGlobals();
    }
  });

  it.each(LIVE_PRACTICE_EXAMPLES)('preflights $label with the exact configured ranges', (example) => {
    wasm.initSync({ module: readFileSync('lib/postflop/pkg/postflop_core_bg.wasm') });
    const { game, reason } = configuredStudyGame(example.draft(), example.street, example.menu);
    expect(reason).toBeUndefined();
    const inspection = JSON.parse(wasm.postflop_request(JSON.stringify({ schemaVersion: 1, op: 'inspect', game }))) as CoreReply;
    if (!inspection.ok) throw new Error(JSON.stringify(inspection.error));
    expect(inspection.result.actions.some(action => action.kind === 'bet')).toBe(true);
    for (const [seat, range] of inspection.result.canonicalGame.ranges.entries()) {
      expect(range).toHaveLength(game.ranges[seat].length);
      expect(new Set(range.map(combo => combo.weight)).size).toBeGreaterThan(1);
    }
    const options = { targetPotFraction: LIVE_PRACTICE_TARGET, memoryBudgetBytes: LIVE_PRACTICE_MEMORY_BYTES };
    const plan = decodeSolverPlan(wasm.postflop_solver_plan(JSON.stringify({ game, options }), 0), 0);
    expect(plan.fits).toBe(true);
  });
});
