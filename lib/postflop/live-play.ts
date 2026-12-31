import { gradeLiveAction } from './live-feedback';
import { cardsForCombo, LiveRanges, sampleWeighted } from './live-ranges';
import { requireData, samePath, validPath } from './protocol';
import type { LiveCommand, LiveFeedback, LiveFrame, LiveSeat } from './live-types';
import type { CoreReply, CoreRequest, PostflopGameSpec, RiverView } from './types';

interface PrivateHand {
  startPath: string[];
  hero: LiveSeat;
  keys: [number, number];
  ranges: LiveRanges;
  view: RiverView;
  feedback: LiveFeedback[];
}

/** Worker-only. A hand moves along a single frozen strategy. Private cards are
 * sampled once, even when a user takes an action with zero strategy frequency. */
export class LivePlay {
  private hand: PrivateHand | null = null;

  constructor(
    private game: PostflopGameSpec,
    private read: (path: string[]) => RiverView,
    private replay: (request: CoreRequest) => CoreReply,
    private random: () => number = Math.random,
  ) {}

  run(command: LiveCommand): LiveFrame {
    requireData(validPath(command.path), 'live path');
    if (command.kind === 'deal') {
      this.hand = null;
      return this.advance(this.deal(command));
    }
    const hand = this.hand;
    requireData(command.kind === 'act' && hand && samePath(command.path, hand.view.path), 'live hand changed');
    const feedback = gradeLiveAction(hand.view, hand.hero, hand.keys[hand.hero], command.actionId);
    // A failed continuation cannot be reused with a partially updated range.
    this.hand = null;
    this.step(hand, command.actionId);
    hand.feedback.push(feedback);
    return this.advance(hand);
  }

  private deal({ hero, heroKey, path }: Extract<LiveCommand, { kind: 'deal' }>): PrivateHand {
    requireData(hero === 0 || hero === 1, 'live seat');
    const ranges = new LiveRanges(this.game);
    let view = this.read([]);
    for (const event of path) view = this.next(view, event, ranges);
    requireData(view.state.phase === 'decision' && !view.zeroReach, 'choose a reachable starting decision');
    const keys = heroKey === undefined ? ranges.sample(this.random) : ranges.sample(this.random, hero, heroKey);
    return { hero, keys, startPath: [...path], ranges, view, feedback: [] };
  }

  private next(view: RiverView, event: string, ranges: LiveRanges): RiverView {
    requireData(view.path.length < 128, 'live path exceeds study depth');
    if (view.state.phase === 'chance') {
      const next = view.chanceCards.find(({ card }) => event === `card:${card}`);
      requireData(next, 'card outside the solved tree');
      ranges.dealCard(next.card);
    } else {
      requireData(view.state.phase === 'decision' && view.actions.some(a => a.id === event), 'action outside the solved tree');
      ranges.observe(view, event);
    }
    const path = [...view.path, event];
    const child = this.read(path);
    requireData(child.gameKey === view.gameKey && child.strategyKey === view.strategyKey && samePath(child.path, path),
      'live continuation changed');
    return child;
  }

  private step(hand: PrivateHand, event: string) {
    hand.view = this.next(hand.view, event, hand.ranges);
  }

  private advance(hand: PrivateHand): LiveFrame {
    const { hero, keys, ranges } = hand;
    const opponent = hero === 0 ? 1 : 0;
    const holes: [[number, number], [number, number]] = [cardsForCombo(keys[0]), cardsForCombo(keys[1])];
    while (true) {
      const { view } = hand;
      if (view.state.phase === 'chance') {
        // The public chance weights integrate unknown hands. For this actual
        // pair of hands each of the remaining cards is equally likely.
        const blocked = new Set([...holes[0], ...holes[1], ...view.state.board]);
        const cards = view.chanceCards.filter(({ card }) => !blocked.has(card));
        requireData(cards.length === 52 - blocked.size, 'missing public runout');
        const index = sampleWeighted(cards.map(() => 1), this.random);
        this.step(hand, `card:${cards[index].card}`);
      } else if (view.state.phase === 'decision' && view.state.toAct === opponent) {
        const row = view.rows.find(item => item.comboKey === keys[opponent]);
        requireData(row && row.probabilities.length === view.actions.length, 'missing opponent strategy');
        this.step(hand, view.actions[sampleWeighted(row.probabilities, this.random)].id);
      } else break;
    }
    const { state, path, actions, gameKey } = hand.view;
    let settlement: LiveFrame['settlement'] = null;
    if (state.phase === 'fold' || state.phase === 'showdown') {
      // Ask the same portable rules engine for the dealt payout. The range
      // expectation in a terminal study view is a different quantity.
      const reply = this.replay({
        schemaVersion: 1, op: 'replay', game: this.game,
        events: path.map(id => id.startsWith('card:') ? { kind: 'card', card: Number(id.slice(5)) } : { kind: 'action', id }),
        showdown: state.phase === 'showdown' ? holes : null,
      });
      requireData(reply.ok && reply.result.gameKey === gameKey && reply.result.state.phase === state.phase &&
        reply.result.settlement, 'live settlement unavailable');
      const { winner, netChips } = reply.result.settlement;
      settlement = { winner, netChips };
    } else {
      requireData(state.phase === 'decision' && state.toAct === hero &&
        hand.view.rows.some(row => row.comboKey === keys[hero]), 'missing hero strategy');
      this.hand = hand;
    }
    return {
      hero, heroKey: keys[hero], opponentKey: state.phase === 'showdown' ? keys[opponent] : null,
      path, startPath: hand.startPath, state, actions, feedback: [...hand.feedback], settlement,
      ranges: ranges.publicRanges(), opponentRange: ranges.opponentRange(hero, keys[hero]),
    };
  }
}
