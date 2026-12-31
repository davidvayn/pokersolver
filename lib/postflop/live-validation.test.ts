import { readFileSync } from 'node:fs';
import { beforeAll, describe, expect, it } from 'vitest';
import { comboKey } from '@/lib/cards';
import { cardsForCombo } from './live-ranges';
import type { LiveCommand, LiveFeedback, LiveFrame, LiveSeat } from './live-types';
import { validateLiveFrame } from './live-validation';
import * as wasm from './pkg/postflop_core.js';
import { testGame } from './test-support';
import type { CoreReply, CoreRequest, PostflopGameSpec } from './types';

const keys = [comboKey(50, 51), comboKey(46, 47)] as const;
const deal = (hero: LiveSeat = 0, path: string[] = []): LiveCommand => ({ kind: 'deal', hero, path, heroKey: keys[hero] });
const act = (path: string[] = [], actionId = 'check'): LiveCommand => ({ kind: 'act', path, actionId });

function replay(game: PostflopGameSpec, path: string[], showdown?: CoreRequest['showdown']) {
  const events = path.map(id => id.startsWith('card:') ? { kind: 'card', card: Number(id.slice(5)) } : { kind: 'action', id });
  const reply: CoreReply = JSON.parse(wasm.postflop_request(JSON.stringify({ schemaVersion: 1, op: 'replay', game, events, showdown })));
  if (!reply.ok) throw new Error(reply.error.message);
  return reply.result;
}

function frameAt(game: PostflopGameSpec, path: string[] = [], hero: LiveSeat = 0, startPath: string[] = []): LiveFrame {
  let { state, actions, settlement } = replay(game, path);
  const opponent = hero === 0 ? 1 : 0;
  const shown = state.phase === 'showdown';
  if (shown) ({ state, actions, settlement } = replay(game, path, [cardsForCombo(keys[0]), cardsForCombo(keys[1])]));
  return {
    hero, heroKey: keys[hero], opponentKey: shown ? keys[opponent] : null, startPath, path, state, actions,
    ranges: [[{ comboKey: keys[0], weight: 1 }], [{ comboKey: keys[1], weight: 1 }]],
    opponentRange: [{ comboKey: keys[opponent], weight: 1 }],
    feedback: [],
    settlement: settlement && { winner: settlement.winner, netChips: settlement.netChips },
  };
}

function grade(frame: LiveFrame, choice: string): LiveFeedback {
  const actions = frame.actions.map((action, i) => ({ action, probability: i === 0 ? 1 : 0, evBb: i }));
  const bestEvBb = actions.length - 1;
  return {
    path: frame.path, board: frame.state.board, choice, actions, policyEvBb: 0, bestEvBb,
    lossBb: bestEvBb - actions.find(row => row.action.id === choice)!.evBb,
  };
}

describe('live reply validation', () => {
  beforeAll(() => wasm.initSync({ module: readFileSync(new URL('./pkg/postflop_core_bg.wasm', import.meta.url)) }));

  it('accepts canonical Rust state when dealing from a line or advancing to the next hero decision', () => {
    const game = testGame([10, 0, 5]);
    const initial = frameAt(game);
    expect(() => validateLiveFrame(initial, game, deal(), null)).not.toThrow();
    const path = ['check'];
    expect(() => validateLiveFrame(frameAt(game, path, 1, path), game, deal(1, path), null)).not.toThrow();
    expect(() => validateLiveFrame(frameAt(game, path, 1), game, deal(1), null)).not.toThrow();

    const next = frameAt(game, ['check', 'check', 'card:23']);
    next.feedback = [grade(initial, 'check')];
    expect(() => validateLiveFrame(next, game, act(), initial)).not.toThrow();
  });

  it('keeps a conditioned opponent range when both public marginals are off-policy', () => {
    const game = testGame([10, 0, 5]);
    const initial = frameAt(game);
    const next = frameAt(game, ['check', 'check', 'card:23']);
    next.feedback = [grade(initial, 'check')];
    next.ranges = [[], []];
    expect(() => validateLiveFrame(next, game, act(), initial)).not.toThrow();
    next.ranges[0] = initial.ranges[0];
    expect(() => validateLiveFrame(next, game, act(), initial)).toThrow('joint reach');
  });

  it('uses the advanced pot for pot-relative wagers after a called bet', () => {
    const game = testGame([10, 0, 5]);
    game.betting.streets[0].bets[0] = [{ kind: 'to', chips: 2000 }];
    game.betting.streets[1].bets[0] = [{ kind: 'pot', basisPoints: 5000 }];
    const initial = frameAt(game);
    const next = frameAt(game, ['wager:2000', 'call', 'card:23']);
    next.feedback = [grade(initial, 'wager:2000')];
    expect(next.actions.map(action => action.id)).toEqual(['check', 'wager:7000']);
    expect(() => validateLiveFrame(next, game, act([], 'wager:2000'), initial)).not.toThrow();
  });

  it('accepts a fold with the unmatched root wager returned and keeps the opponent hidden', () => {
    const game = testGame();
    Object.assign(game, { toAct: 1, acted: [true, false], streetBets: [2000, 0], lastFullRaise: 2000 });
    game.betting.maxRaises = 0;
    const initial = frameAt(game, [], 1);
    const terminal = frameAt(game, ['fold'], 1);
    terminal.feedback = [grade(initial, 'fold')];
    expect(terminal.settlement).toEqual({ winner: 0, netChips: [12_000, 0] });
    expect(() => validateLiveFrame(initial, game, deal(1), null)).not.toThrow();
    expect(() => validateLiveFrame(terminal, game, act([], 'fold'), initial)).not.toThrow();
    terminal.opponentKey = keys[0];
    expect(() => validateLiveFrame(terminal, game, act([], 'fold'), initial)).toThrow('card visibility');
  });

  it('accepts an all-in runout and validates the showdown settlement ledger', () => {
    const game = testGame([10, 0, 5]);
    game.stacks = [1000, 1000];
    game.betting.includeAllIn = true;
    const initial = frameAt(game);
    const path = ['wager:1000', 'call', 'card:23', 'card:28'];
    const terminal = frameAt(game, path);
    terminal.feedback = [grade(initial, 'wager:1000')];
    const command = act([], 'wager:1000');
    expect(terminal.settlement).toEqual({ winner: 0, netChips: [11_000, -1000] });
    expect(() => validateLiveFrame(terminal, game, command, initial)).not.toThrow();
    terminal.settlement!.netChips = [10_999, -999];
    expect(() => validateLiveFrame(terminal, game, command, initial)).toThrow('settlement chips');
    terminal.opponentKey = keys[0];
    expect(() => validateLiveFrame(terminal, game, command, initial)).toThrow('blockers');
  });

  it('accepts an odd-chip split using the root-incremental chip basis', () => {
    const game = testGame([32, 36, 40, 44, 48]);
    game.potBeforeStreet = 10_001;
    const initial = frameAt(game);
    const terminal = frameAt(game, ['check', 'check']);
    terminal.feedback = [grade(initial, 'check')];
    expect(terminal.settlement).toEqual({ winner: null, netChips: [5001, 5000] });
    expect(() => validateLiveFrame(terminal, game, act(), initial)).not.toThrow();
  });

  it('rejects hidden data on nested objects and arrays', () => {
    const game = testGame();
    const stateLeak = frameAt(game);
    Object.assign(stateLeak.state, { opponentCards: cardsForCombo(keys[1]) });
    expect(() => validateLiveFrame(stateLeak, game, deal(), null)).toThrow('public state fields');
    const rowLeak = frameAt(game);
    Object.assign(rowLeak.ranges[1][0], { sampled: true });
    expect(() => validateLiveFrame(rowLeak, game, deal(), null)).toThrow('range support');
    const arrayLeak = frameAt(game);
    Object.assign(arrayLeak.actions, { opponentKey: keys[1] });
    expect(() => validateLiveFrame(arrayLeak, game, deal(), null)).toThrow('action fields');
  });

  it('rejects malformed, blocked, and unnormalized range rows', () => {
    const game = testGame();
    const blocked = comboKey(0, 45);
    game.ranges[1].push({ comboKey: blocked, weight: 1 });
    const frame = frameAt(game);
    frame.opponentRange = [{ comboKey: blocked, weight: 1 }];
    expect(() => validateLiveFrame(frame, game, deal(), null)).toThrow('range support');
    frame.opponentRange = [{ comboKey: keys[1], weight: 0.5 }];
    expect(() => validateLiveFrame(frame, game, deal(), null)).toThrow('range total');
    frame.opponentRange.push({ ...frame.opponentRange[0] });
    expect(() => validateLiveFrame(frame, game, deal(), null)).toThrow('range support');
  });

  it('checks action and history continuity plus the recorded loss and unavailable values', () => {
    const game = testGame([10, 0, 5]);
    const first = frameAt(game);
    const second = frameAt(game, ['check', 'check', 'card:23']);
    second.feedback = [grade(first, 'check')];
    const third = frameAt(game, [...second.path, 'check', 'check', 'card:28']);
    third.feedback = [...second.feedback, grade(second, 'check')];
    expect(() => validateLiveFrame(third, game, act(second.path), second)).not.toThrow();
    expect(() => validateLiveFrame(third, game, act(), first)).toThrow('continuity');
    const skipped = { ...third, feedback: [grade(first, 'check')] };
    expect(() => validateLiveFrame(skipped, game, act(), first)).toThrow('skipped a hero decision');
    const corrupted = structuredClone(third);
    corrupted.feedback[0].lossBb = 1;
    expect(() => validateLiveFrame(corrupted, game, act(second.path), second)).toThrow('feedback EV or loss');
    const changed = corrupted.feedback[0];
    changed.actions[0].evBb = changed.policyEvBb = changed.bestEvBb = 1;
    changed.lossBb = 0;
    expect(() => validateLiveFrame(corrupted, game, act(second.path), second)).toThrow('feedback continuity');
    corrupted.feedback[0] = second.feedback[0];
    const last = corrupted.feedback[1];
    last.actions[0].evBb = null;
    expect(() => validateLiveFrame(corrupted, game, act(second.path), second)).toThrow('unavailable EVs');
    last.policyEvBb = last.bestEvBb = last.lossBb = null;
    expect(() => validateLiveFrame(corrupted, game, act(second.path), second)).not.toThrow();
  });
});
