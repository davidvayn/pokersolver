import { describe, expect, it } from 'vitest';
import { OpponentObservations } from './opponent-observations';
import type { CompletedOpponentHand, PublicPreflopAction } from './opponent-observations';

const raise = (seat: 0 | 1, raiseToBb: number): PublicPreflopAction => ({ seat, kind: 'raise', raiseToBb });
const act = (seat: 0 | 1, kind: 'fold' | 'call' | 'check'): PublicPreflopAction => ({ seat, kind });
const open = raise(1, 2.5);
const threeBet = raise(0, 10);
const fourBet = raise(1, 25);
const fiveBet = raise(0, 60);

function hand(handId: string, actions: PublicPreflopAction[], extra: Partial<CompletedOpponentHand> = {}): CompletedOpponentHand {
  return { opponentId: 'Opponent A', handId, depth: 100, opponentSeat: 0, actions, ...extra };
}

describe('modeled preflop opponent observations', () => {
  it('counts each reached decision and separates opponent, depth, and seat', () => {
    const ledger = new OpponentObservations();
    ledger.recordCompletedHand(hand('1', [open, threeBet, fourBet, fiveBet, act(1, 'call')]));
    ledger.recordCompletedHand(hand('2', [open, act(0, 'call')]));
    ledger.recordCompletedHand(hand('1', [open, act(0, 'call')], { opponentId: 'Opponent B' }));
    ledger.recordCompletedHand(hand('3', [open, act(0, 'fold')], { depth: 200 }));
    ledger.recordCompletedHand(hand('4', [open, threeBet, fourBet, fiveBet, act(1, 'call')], { opponentSeat: 1 }));

    expect(ledger.evidence('Opponent A', 100, 'single', 0)).toEqual({
      depth: 100, decision: 'vsOpen', action: 'call', taken: 1, opportunities: 2,
    });
    expect(ledger.evidence('Opponent A', 100, 'threeBet', 0)).toEqual({
      depth: 100, decision: 'vsOpen', action: 'raise', taken: 1, opportunities: 2,
    });
    expect(ledger.evidence('Opponent A', 100, 'fourBet', 0)).toMatchObject({
      decision: 'vsFourBet', action: 'call', taken: 0, opportunities: 1,
    });
    expect(ledger.evidence('Opponent A', 100, 'fiveBet', 0)).toMatchObject({
      decision: 'vsFourBet', action: 'raise', taken: 1, opportunities: 1,
    });
    expect(ledger.evidence('Opponent A', 100, 'fiveBet', 1)).toMatchObject({
      decision: 'vsFiveBet', action: 'call', taken: 1, opportunities: 1,
    });
    expect(ledger.evidence('Opponent A', 200, 'single', 0)).toMatchObject({ taken: 0, opportunities: 1 });
    expect(ledger.evidence('Opponent A', 200, 'single', 1)).toBeUndefined();
    expect(ledger.evidence('Opponent B', 100, 'single', 0)).toMatchObject({ taken: 1, opportunities: 1 });
  });

  it('includes off-size raises and limps at the reached decision and excludes the subsequent off-model line', () => {
    const ledger = new OpponentObservations();
    const button = { opponentSeat: 1 } as const;
    ledger.recordCompletedHand(hand('1', [raise(1, 2), threeBet, act(1, 'call')], button));
    ledger.recordCompletedHand(hand('2', [act(1, 'call'), act(0, 'check')], button));
    ledger.recordCompletedHand(hand('3', [open, raise(0, 7.5), fourBet, act(0, 'call')]));
    ledger.recordCompletedHand(hand('4', [raise(1, 2), act(0, 'call')]));

    expect(ledger.evidence('Opponent A', 100, 'single', 1)).toMatchObject({ taken: 1, opportunities: 2 });
    expect(ledger.evidence('Opponent A', 100, 'threeBet', 1)).toBeUndefined();
    expect(ledger.evidence('Opponent A', 100, 'single', 0)).toMatchObject({ taken: 0, opportunities: 1 });
    expect(ledger.evidence('Opponent A', 100, 'threeBet', 0)).toMatchObject({ taken: 1, opportunities: 1 });
    expect(ledger.evidence('Opponent A', 100, 'fourBet', 0)).toBeUndefined();
  });

  it('counts a public hand ID once per opponent even when a duplicate has a different depth or line', () => {
    const ledger = new OpponentObservations();
    const first = hand('1', [open, act(0, 'call')]);
    expect(ledger.recordCompletedHand(first)).toBe(true);
    expect(ledger.recordCompletedHand(first)).toBe(false);
    expect(ledger.recordCompletedHand(hand('1', [open, act(0, 'fold')], { depth: 200 }))).toBe(false);
    expect(ledger.evidence('Opponent A', 100, 'single', 0)).toMatchObject({ taken: 1, opportunities: 1 });
    expect(ledger.evidence('Opponent A', 200, 'single', 0)).toBeUndefined();
  });

  it.each([
    [open, threeBet, act(0, 'call')],
    [open, threeBet, act(1, 'check')],
    [open, threeBet, raise(1, 11), act(0, 'call')],
    [open, threeBet, raise(1, 101), act(0, 'call')],
    [open, threeBet, raise(1, NaN), act(0, 'call')],
    [open, { seat: 0, kind: 'call', raiseToBb: 10 } as PublicPreflopAction],
    [open, threeBet],
    [open, act(0, 'fold'), act(1, 'call')],
  ].map(actions => ({ actions })))('rejects malformed or incomplete histories without recording their prefix', ({ actions }) => {
    const ledger = new OpponentObservations();
    expect(() => ledger.recordCompletedHand(hand('1', actions))).toThrow();
    expect(ledger.evidence('Opponent A', 100, 'threeBet', 0)).toBeUndefined();
    expect(ledger.recordCompletedHand(hand('1', [open, act(0, 'call')]))).toBe(true);
  });

  it('accepts a legal short effective all-in as an off-size raise and counts the facing opportunity', () => {
    const ledger = new OpponentObservations();
    ledger.recordCompletedHand(hand('1', [open, threeBet, fourBet, raise(0, 99), raise(1, 100), act(0, 'call')]));
    expect(ledger.evidence('Opponent A', 100, 'fiveBet', 0)).toMatchObject({ taken: 1, opportunities: 1 });
  });
});
