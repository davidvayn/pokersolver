import { describe, expect, it } from 'vitest';
import reference from '@/data/postflop/reference-v1.json';
import benchmark from '@/data/postflop/benchmark-v1.json';
import pins from '@/data/postflop/legacy-pins-v1.json';
import { createHash } from 'node:crypto';
import { readFileSync } from 'node:fs';
import { applyAction, totalPotBb } from '@/lib/practice-engine';
import type { HandState, LegalAction, Seat } from '@/lib/practice-types';

const seats: [Seat, Seat] = ['big-blind', 'button-small-blind'];

describe('general postflop M0 reference contract', () => {
  it('preserves the active Practice manifest and accepted catalog identities', () => {
    for (const file of pins.files) {
      expect(createHash('sha256').update(readFileSync(file.path)).digest('hex')).toBe(file.sha256);
    }
  });
  it.each(reference.fixtures.filter((f) => f.oracle === 'legacy-engine'))(
    'reproduces $id through the unchanged independent hand engine', (fixture) => {
      const g = fixture.game;
      const unit = g.unitsPerBb;
      const cards = fixture.showdown ?? [[48, 51], [44, 47]];
      const future = fixture.events.flatMap((e) => 'card' in e ? [e.card!] : []);
      const record = (values: number[]) => Object.fromEntries(seats.map((s, p) => [s, values[p] / unit])) as Record<Seat, number>;
      let state: HandState = {
        id: fixture.id, modelVersion: 'm0-reference-only',
        depthBb: (g.potBeforeStreet + g.stacks[0] + g.stacks[1] + g.streetBets[0] + g.streetBets[1]) / unit / 2,
        button: 'button-small-blind', hero: 'big-blind',
        street: g.board.length === 3 ? 'flop' : g.board.length === 4 ? 'turn' : 'river',
        board: [...g.board], holeCards: { 'big-blind': cards[0] as [number, number], 'button-small-blind': cards[1] as [number, number] },
        // The dealt-hand oracle burns a card before each arrival; public-core
        // events specify only the observed board and have no invented burns.
        deck: future.flatMap((card, i) => [i + 1, card]).reverse(), potBb: g.potBeforeStreet / unit,
        stacksBb: record(g.stacks), streetBetsBb: record(g.streetBets),
        totalCommittedBb: record(g.streetBets.map((b) => b + g.potBeforeStreet / 2)),
        toAct: seats[g.toAct], pendingActors: seats.filter((_, p) => !g.acted[p]),
        lastFullRaiseBb: g.lastFullRaise / unit, raiseReopened: true,
        actionHistory: [], terminal: false, result: null,
      };
      let observedBoard = g.board.length;
      for (const event of fixture.events) {
        if ('card' in event) {
          expect(state.board[observedBoard++]).toBe(event.card);
          continue;
        }
        const id = event.id!;
        let action: LegalAction;
        if (id.startsWith('wager:')) {
          const target = Number(id.slice(6)) / unit;
          const maximum = Math.max(...Object.values(state.streetBetsBb));
          action = { id, kind: maximum > 0 ? 'raise' : 'bet', label: id, amountToBb: target };
        } else action = { id, kind: id as 'check' | 'call' | 'fold', label: id };
        state = applyAction(state, action);
      }
      expect(state.terminal).toBe(true);
      expect(seats.map((s) => Math.round(state.stacksBb[s] * unit))).toEqual(fixture.expected.settledStacks);
      expect(Math.round(state.result!.potBb * unit)).toBe(fixture.expected.pot);
      expect(fixture.expected.netChips.reduce((a, b) => a + b, 0))
        .toBe(g.potBeforeStreet + g.streetBets[0] + g.streetBets[1]);
      expect(totalPotBb(state)).toBeGreaterThanOrEqual(0);
    }
  );

  it('freezes a balanced timing/stress matrix without claiming any solve timings', () => {
    expect(benchmark.status).toBe('prespecified-not-measured');
    expect(benchmark.cases).toHaveLength(24);
    expect(new Set(benchmark.cases.map((c) => c.id)).size).toBe(24);
    for (const length of [3, 4, 5]) expect(benchmark.cases.filter((c) => c.board.length === length)).toHaveLength(8);
    for (const c of benchmark.cases) {
      expect(new Set(c.board).size).toBe(c.board.length);
      expect(c.board.every((card) => Number.isInteger(card) && card >= 0 && card < 52)).toBe(true);
      expect(c.stacksBb.every((stack) => stack > 0)).toBe(true);
      expect(c.regularBetBps.length).toBeLessThanOrEqual(3);
      expect(c.rangeProfiles.every((profile) => profile in benchmark.profiles)).toBe(true);
    }
    expect(benchmark.cases.filter((c) => c.rangeProfiles.every((p) => p === 'full')).length).toBeGreaterThanOrEqual(6);
    expect(benchmark.quality).toEqual({ metric: 'nashconv', startingPotFraction: 0.005 });
    expect(benchmark.qualificationRepeatsPerCase).toBe(30);
  });
});
