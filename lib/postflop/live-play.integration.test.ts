import { readFileSync } from 'node:fs';
import { afterAll, beforeAll, describe, expect, it } from 'vitest';
import { comboKey, parseBoard } from '@/lib/cards';
import { LivePlay } from './live-play';
import type { LiveCommand, LiveFrame, LiveSeat, LiveWeight } from './live-types';
import { validateLiveFrame } from './live-validation';
import * as wasm from './pkg/postflop_core.js';
import { validateView } from './protocol';
import type { CoreReply, CoreRequest, PostflopGameSpec, RiverSnapshot, RiverView } from './types';

function holding(label: string, weight: number) {
  const cards = parseBoard(label);
  return { comboKey: comboKey(cards[0], cards[1]), cards, weight };
}

const hero = holding('As2d', 1);
const villain = holding('Jh2h', 1);
const stranded = holding('AsJh', 0.2);
const blocker = holding('2sKh', 0.5);
const facingBet = holding('AsKh', 0.75);
const holdings = [
  [hero, holding('KcKd', 0.5), holding('2sQd', 0.25), stranded],
  [villain, blocker, facingBet],
] as const;
const game: PostflopGameSpec = {
  schemaVersion: 1,
  unitsPerBb: 1_000,
  board: parseBoard('2c3d4h8s'),
  potBeforeStreet: 10_000,
  stacks: [3_000, 3_000],
  streetBets: [0, 0],
  toAct: 0,
  acted: [false, false],
  lastFullRaise: 1_000,
  raises: 0,
  ranges: [
    holdings[0].map(({ comboKey, weight }) => ({ comboKey, weight })),
    holdings[1].map(({ comboKey, weight }) => ({ comboKey, weight })),
  ],
  betting: {
    minBet: 1_000,
    maxRaises: 0,
    includeAllIn: false,
    streets: [
      { bets: [[], []], raises: [[], []] },
      { bets: [[{ kind: 'to', chips: 1_000 }], [{ kind: 'to', chips: 1_000 }]], raises: [[], []] },
      { bets: [[], []], raises: [[], []] },
    ],
  },
  payoff: { kind: 'rake-free' },
};
const river = ['check', 'check', 'card:3'];

function freeze(game: PostflopGameSpec) {
  const session = new wasm.RiverSession(JSON.stringify({ game }));
  try {
    session.step(64);
    const snapshot: RiverSnapshot = JSON.parse(session.check());
    expect(snapshot.quality.qualified).toBe(true);
    session.finish_training();
    return {
      session,
      read(path: string[]): RiverView {
        const view: unknown = JSON.parse(session.view(snapshot.strategyKey, JSON.stringify(path)));
        validateView(view, game, snapshot, path);
        return view;
      },
    };
  } catch (error) {
    session.free();
    throw error;
  }
}

let study: ReturnType<typeof freeze>;

function read(path: string[]): RiverView {
  return study.read(path);
}

function replay(request: CoreRequest): CoreReply {
  return JSON.parse(wasm.postflop_request(JSON.stringify(request)));
}

function play(game: PostflopGameSpec, read: (path: string[]) => RiverView, random = () => 0) {
  const live = new LivePlay(game, read, replay, random);
  let previous: LiveFrame | null = null;
  return (command: LiveCommand) => {
    const frame = live.run(command);
    validateLiveFrame(frame, game, command, command.kind === 'act' ? previous : null);
    previous = frame;
    return frame;
  };
}

// Enumerate the compatible deals and apply each public action to the appropriate
// holding. A particular legal river has the same likelihood for every surviving
// pair, so its probability cancels when normalizing these distributions.
function expectRanges(frame: LiveFrame) {
  const pairs = holdings[0].flatMap(oop => holdings[1].flatMap(ip => {
    const cards = [...oop.cards, ...ip.cards];
    return new Set(cards).size !== cards.length || cards.some(card => frame.state.board.includes(card))
      ? [] : [{ keys: [oop.comboKey, ip.comboKey], weight: oop.weight * ip.weight }];
  }));
  frame.path.forEach((event, i) => {
    if (event.startsWith('card:')) return;
    const node = read(frame.path.slice(0, i));
    const index = node.actions.findIndex(action => action.id === event);
    for (const pair of pairs) {
      const row = node.rows.find(row => row.comboKey === pair.keys[node.state.toAct!])!;
      pair.weight *= row.probabilities[index];
    }
  });

  function expectMarginal(actual: LiveWeight[], seat: LiveSeat, conditional = false) {
    const expected = new Map<number, number>();
    for (const { keys, weight } of pairs) {
      if (!weight || conditional && keys[frame.hero] !== frame.heroKey) continue;
      expected.set(keys[seat], (expected.get(keys[seat]) ?? 0) + weight);
    }
    const mass = [...expected.values()].reduce((sum, weight) => sum + weight, 0);
    expect(new Set(actual.map(row => row.comboKey))).toEqual(new Set(expected.keys()));
    expect(actual).toHaveLength(expected.size);
    for (const row of actual) expect(row.weight).toBeCloseTo(expected.get(row.comboKey)! / mass, 11);
  }
  expectMarginal(frame.ranges[0], 0);
  expectMarginal(frame.ranges[1], 1);
  expectMarginal(frame.opponentRange, frame.hero === 0 ? 1 : 0, true);
}

describe('live play with a frozen scalar WASM policy', () => {
  beforeAll(() => {
    wasm.initSync({ module: readFileSync(new URL('./pkg/postflop_core_bg.wasm', import.meta.url)) });
    study = freeze(game);
  });
  afterAll(() => study?.session.free());

  it('grades the hero’s exact combo and advances the bot and private-card-safe river to showdown', () => {
    const run = play(game, read);
    const first = run({ kind: 'deal', hero: 0, heroKey: hero.comboKey, path: [] });
    expect(first).toMatchObject({ hero: 0, heroKey: hero.comboKey, opponentKey: null, path: [], feedback: [] });
    expectRanges(first);
    expect(() => run({ kind: 'act', path: ['check'], actionId: 'check' })).toThrow();
    expect(() => run({ kind: 'act', path: [], actionId: 'wager:2500' })).toThrow();

    // The first three cards by card ID are already on the board or privately dealt.
    // The fourth card removes one other holding from both public ranges.
    const next = run({ kind: 'act', path: [], actionId: 'check' });
    expect(next).toMatchObject({ opponentKey: null, path: river, state: { phase: 'decision', toAct: 0, board: [...game.board, 3] } });
    expectRanges(next);
    expect(next.opponentRange).toEqual([{ comboKey: villain.comboKey, weight: 1 }]);
    const root = read([]);
    const row = root.rows.find(row => row.comboKey === hero.comboKey)!;
    const best = Math.max(...row.actionEvBb.map(ev => ev!));
    expect(next.feedback).toEqual([{
      path: [],
      board: game.board,
      choice: 'check',
      actions: root.actions.map((action, i) => ({ action, probability: row.probabilities[i], evBb: row.actionEvBb[i] })),
      policyEvBb: row.policyEvBb,
      bestEvBb: best,
      lossBb: best - row.actionEvBb[0]!,
    }]);
    expect(next.feedback[0].lossBb).toBeGreaterThan(1);

    const end = run({ kind: 'act', path: next.path, actionId: 'check' });
    expect(end).toMatchObject({
      path: [...river, 'check', 'check'],
      state: { phase: 'showdown' },
      opponentKey: villain.comboKey,
      settlement: { winner: 0, netChips: [10_000, 0] },
      actions: [],
    });
    expect(end.feedback).toHaveLength(2);
    expect(end.feedback[1]).toMatchObject({ path: river, bestEvBb: 10, lossBb: 0 });
  });

  it('updates IP’s public and blocker-conditioned ranges when OOP acts automatically', () => {
    const run = play(game, read);
    const frame = run({ kind: 'deal', hero: 1, heroKey: blocker.comboKey, path: [] });
    expect(frame).toMatchObject({ hero: 1, opponentKey: null, startPath: [], path: ['check'], state: { toAct: 1 } });
    expectRanges(frame);
    expect(frame.ranges[0].find(row => row.comboKey === stranded.comboKey)?.weight).toBeGreaterThan(0.99);
  });

  it('deals from the selected public history and keeps the bot’s holding private after a fold', () => {
    const run = play(game, read, () => 0.5);
    const branch = run({ kind: 'deal', hero: 1, path: ['check'] });
    expect(branch).toMatchObject({ heroKey: blocker.comboKey, startPath: ['check'], path: ['check'], feedback: [] });
    expectRanges(branch);

    const path = ['wager:1000'];
    const first = run({ kind: 'deal', hero: 1, heroKey: facingBet.comboKey, path });
    expect(first).toMatchObject({ heroKey: facingBet.comboKey, opponentKey: null, startPath: path, path, feedback: [] });
    expectRanges(first);
    const end = run({ kind: 'act', path, actionId: 'fold' });
    expect(end).toMatchObject({
      path: [...path, 'fold'],
      state: { phase: 'fold' },
      opponentKey: null,
      settlement: { winner: 0, netChips: [10_000, 0] },
      actions: [],
    });
    expect(end.feedback[0].lossBb).toBeCloseTo(1.1818181818181819, 10);
  });

  it('does not deal a board-legal combo with no compatible opponent reach', () => {
    const row = read(river).rows.find(row => row.comboKey === stranded.comboKey);
    expect(row).toMatchObject({ actionEvBb: [null], policyEvBb: null });
    const run = play(game, read);
    expect(() => run({ kind: 'deal', hero: 0, heroKey: stranded.comboKey, path: river })).toThrow();
  });

  it('accepts a river percentage size computed from the pot after a called turn bet', () => {
    const riverBetGame = structuredClone(game);
    riverBetGame.betting.streets[2].bets[0] = [{ kind: 'pot', basisPoints: 1_000 }];
    const frozen = freeze(riverBetGame);
    try {
      let roll = 0;
      const run = play(riverBetGame, frozen.read, () => roll);
      run({ kind: 'deal', hero: 0, heroKey: hero.comboKey, path: [] });
      const facingWager = frozen.read(['wager:1000']);
      const response = facingWager.rows.find(row => row.comboKey === villain.comboKey)!;
      expect(response.probabilities[1]).toBeGreaterThan(0);
      roll = (response.probabilities[0] + 1) / 2;

      const frame = run({ kind: 'act', path: [], actionId: 'wager:1000' });
      expect(frame.path.slice(0, 2)).toEqual(['wager:1000', 'call']);
      expect(frame.state).toMatchObject({ phase: 'decision', potBeforeStreet: 12_000 });
      expect(frame.actions.map(action => action.id)).toEqual(['check', 'wager:1200']);
    } finally {
      frozen.session.free();
    }
  });

  it('runs out both streets after calling a flop all-in', () => {
    const oop = holding('AsAd', 1).comboKey;
    const ip = holding('KsKd', 1).comboKey;
    const allInGame: PostflopGameSpec = {
      ...game,
      board: game.board.slice(0, 3),
      stacks: [1_000, 0],
      streetBets: [0, 1_000],
      acted: [false, true],
      ranges: [[{ comboKey: oop, weight: 1 }], [{ comboKey: ip, weight: 1 }]],
    };
    const frozen = freeze(allInGame);
    try {
      const run = play(allInGame, frozen.read);
      const first = run({ kind: 'deal', hero: 0, path: [] });
      expect(first.opponentKey).toBeNull();

      const end = run({ kind: 'act', path: [], actionId: 'call' });
      expect(end).toMatchObject({
        path: ['call', 'card:1', 'card:2'],
        state: { phase: 'showdown' },
        opponentKey: ip,
        settlement: { winner: 0, netChips: [11_000, 0] },
        actions: [],
      });
      expect(end.feedback).toHaveLength(1);
    } finally {
      frozen.session.free();
    }
  });
});
