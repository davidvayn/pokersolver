import { describe, expect, it } from 'vitest';
import { parseOpponentLog, summarizeOpponentLog } from './opponent-import';

const generic = (handId: string, depth = 100) => ({
  handId,
  depth,
  opponentSeat: 0,
  actions: [{ seat: 1, kind: 'raise', raiseToBb: 2.5 }, { seat: 0, kind: 'call' }],
});

const slumbot = (no: number, client_pos: number, action: string) => ({ no, client_pos, action });

describe('completed public opponent log import', () => {
  it('creates an independent per-opponent ledger and de-duplicates public hand IDs', () => {
    const original = generic('one');
    const conflict = { ...original, actions: [{ seat: 1, kind: 'raise', raiseToBb: 2.5 }, { seat: 0, kind: 'fold' }] };
    const log = JSON.stringify([original, original, conflict, generic('two', 200)]);
    const a = parseOpponentLog(log, 'one opponent');
    const b = parseOpponentLog(log, 'another opponent');
    expect(a.evidence('one opponent', 100, 'single', 0)).toEqual({
      depth: 100, decision: 'vsOpen', action: 'call', taken: 1, opportunities: 1,
    });
    expect(a.evidence('another opponent', 100, 'single', 0)).toBeUndefined();
    expect(b.evidence('one opponent', 100, 'single', 0)).toBeUndefined();
    expect(b.evidence('another opponent', 200, 'single', 0)?.taken).toBe(1);
  });

  it('uses only public Slumbot fields and maps client seats to opposing positions', () => {
    const records = [
      slumbot(1, 1, 'b250b1000c/kb200f'),
      slumbot(2, 1, 'b250c/kk/kk/kk'),
      slumbot(3, 0, 'f'),
      slumbot(4, 0, 'b300c/kk/b500c/kk'),
      slumbot(5, 0, 'b20000c///'),
      slumbot(6, 0, 'ck/kb300f'),
    ];
    const input = records.map(row => ({ ...row, hole_cards: 'ignored', choices: { private: 'ignored' } }));
    const summaries = summarizeOpponentLog(JSON.stringify([...input, input[0]]));
    expect(summaries).toEqual([
      { depth: 200, decision: 'vsOpen', action: 'call', taken: 1, opportunities: 2 },
      { depth: 200, decision: 'open', action: 'raise', taken: 2, opportunities: 4 },
      { depth: 200, decision: 'vsOpen', action: 'raise', taken: 1, opportunities: 2 },
    ]);
    expect(summarizeOpponentLog(JSON.stringify(records))).toEqual(summaries);
  });

  it.each(['b250c/b19750c', 'b250c/b19750c//', 'b250c/kk/kk/b19750c'])(
    'recognizes a completed all-in history %s',
    (history) => {
      expect(summarizeOpponentLog(JSON.stringify([slumbot(1, 1, history)]))).toContainEqual({
        depth: 200, decision: 'vsOpen', action: 'call', taken: 1, opportunities: 1,
      });
    },
  );

  it.each(['b250', 'b250c', 'b250c/k', 'b250c/kk/k', 'b250c/b300f/k', 'b20000c//', 'b150f', 'b250c/kk/kk/kk/', 'b250x'])(
    'rejects an incomplete or illegal public action history %s',
    (history) => {
      expect(() => summarizeOpponentLog(JSON.stringify([slumbot(1, 1, history)]))).toThrow(
        'Invalid or incomplete opponent hand at row 1.',
      );
    },
  );

  it('requires closure and supported heads-up depth and seats for generic logs', () => {
    const base = generic('one');
    for (const invalid of [
      { ...base, actions: [base.actions[0]] },
      { ...base, actions: [{ seat: 0, kind: 'fold' }] },
      { ...base, actions: [base.actions[0], { ...base.actions[1], raiseToBb: 2.5 }] },
      { ...base, depth: 20 },
      { ...base, opponentSeat: 2 },
      { ...base, handId: '' },
    ]) {
      expect(() => parseOpponentLog(JSON.stringify([base, invalid]), 'sample opponent')).toThrow('row 2');
    }
  });

  it('allows a single optional declared opponent and rejects inconsistent declarations or formats', () => {
    const original = { ...generic('one'), opponentId: 'declared opponent' };
    const same = { ...generic('two'), opponentId: 'declared opponent' };
    const result = parseOpponentLog(JSON.stringify([original, same]), 'local alias');
    expect(result.evidence('local alias', 100, 'single', 0)?.opportunities).toBe(2);
    for (const other of [generic('two'), { ...same, opponentId: 'someone else' }, { ...same, opponentId: '' }, slumbot(2, 1, 'f')]) {
      expect(() => summarizeOpponentLog(JSON.stringify([original, other]))).toThrow('row 2');
    }
  });

  it('rejects absent, empty or malformed records without echoing source JSON', () => {
    for (const malformed of ['', '[]', '{"hands":[]}', '["omitted-field-value"']) {
      expect(() => summarizeOpponentLog(malformed)).toThrow(/^Expected a (?:nonempty )?JSON array of completed opponent hands\.$/);
    }
  });
});
