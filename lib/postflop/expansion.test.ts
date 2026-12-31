import { readFileSync } from 'node:fs';
import { beforeAll, describe, expect, it } from 'vitest';
import {
  applyExpansionBatch, buildExpandedGame, expansionShortlist, jointRiverShortlist, MAX_EXPANSION_ACTIONS,
  recommendExpansion, referenceExpansionFits, selectExpansion, type ExpansionAction, type ExpansionSize,
} from './expansion';
import * as wasm from './pkg/postflop_core.js';
import { initialRiverDraft, riverGame, type RiverDraft } from './study';
import { testExpandedAudit, testSnapshot } from './test-support';
import type { CoreReply, ExpandedAudit, PostflopGameSpec, RiverTrial } from './types';

function studyGame(patch: Partial<RiverDraft> = {}): PostflopGameSpec {
  return riverGame({ ...initialRiverDraft, board: [0, 5, 10, 23, 28], oopRange: 'AsAh', ipRange: 'KsKh',
    pot: '20', oopStack: '60', ipStack: '60', oopBet: '50%', ipBet: '50%', oopRaise: '', ipRaise: '',
    allIn: true, maxRaises: '1', ...patch });
}

function legalActions(game: PostflopGameSpec, path: string[]) {
  const raw = wasm.postflop_request(JSON.stringify({ schemaVersion: 1, op: 'replay', game,
    events: path.map(id => ({ kind: 'action', id })) }));
  const reply = JSON.parse(raw) as CoreReply;
  if (!reply.ok) throw new Error(`${reply.error.code}: ${reply.error.message}`);
  return reply.result.actions;
}

function keys(actions: ExpansionAction[]) {
  return actions.map(a => `${a.path.join('/')}:${a.actionId}`).sort();
}

function scoredAudit(game: PostflopGameSpec, gain: (action: ExpansionAction) => number): ExpandedAudit {
  return { ...testExpandedAudit(game).audit,
    candidates: buildExpandedGame(game).actions.map(action => ({ actor: action.actor, path: action.path,
      actionId: action.actionId, wagerTargetChips: action.target, gainBb: gain(action) })) };
}

describe('expanded postflop candidates', () => {
  beforeAll(() => { wasm.initSync({ module: readFileSync('lib/postflop/pkg/postflop_core_bg.wasm') }); });

  it('widens the starting street while preserving every configured size and rule', () => {
    const input = studyGame({ board: [0, 5, 10, 23], turnOopBet: '75%,9bb', turnIpBet: '30%', turnOopRaise: '40%' });
    const saved = structuredClone(input);
    const { game, additions, actions } = buildExpandedGame(input);
    const { streets, ...rules } = game.betting;
    expect(input).toEqual(saved);
    expect({ ...game, betting: input.betting }).toEqual(input);
    expect(rules).toMatchObject({ includeAllIn: true, maxRaises: 1, minBet: 1000 });
    expect(streets[0]).toBe(input.betting.streets[0]);
    expect(streets[2]).toBe(input.betting.streets[2]);
    expect(streets[1].bets[0]).toContainEqual({ kind: 'to', chips: 9000 });
    expect(streets[1].raises[0]).toContainEqual({ kind: 'pot', basisPoints: 4000 });
    for (const actor of [0, 1]) expect(additions.filter(s => s.kind === 'bet' && s.actor === actor).map(s => s.basisPoints))
      .toEqual([500, 1000, 5000, 15_000]);
    expect(actions.length).toBeLessThanOrEqual(MAX_EXPANSION_ACTIONS);
  });

  it('matches the actual WASM legal-action additions after checks, bets and check-raises', () => {
    const input = studyGame();
    const { game, actions } = buildExpandedGame(input);
    const sharedPaths = [[], ['check'], ['wager:10000'], ['check', 'wager:10000'], ['wager:60000'], ['check', 'wager:60000']];
    for (const path of sharedPaths) {
      const oldIds = legalActions(input, path).map(a => a.id);
      const newIds = legalActions(game, path).map(a => a.id);
      for (const id of oldIds) expect(newIds).toContain(id);
      const differences = newIds.filter(id => !oldIds.includes(id));
      expect(actions.filter(a => a.path.join('/') === path.join('/')).map(a => a.actionId)).toEqual(differences);
    }
    expect(keys(actions)).toEqual([
      ':wager:1000', ':wager:2000', ':wager:30000', 'check:wager:1000', 'check:wager:2000', 'check:wager:30000',
      'wager:10000:wager:30000', 'wager:10000:wager:50000', 'check/wager:10000:wager:30000', 'check/wager:10000:wager:50000',
    ].sort());
    expect(legalActions(game, ['check', 'wager:10000', 'wager:30000']).map(a => a.id)).toEqual(['fold', 'call']);
  });

  it('respects an outstanding raise, the remaining raise cap and non-reopening short all-ins', () => {
    const input = studyGame({ oopWager: '3', actor: '1', oopActed: true, lastFullRaise: '3', allIn: false });
    const result = buildExpandedGame(input);
    expect(result.actions.map(a => [a.kind, a.target])).toEqual([['raise', 16_000], ['raise', 29_000]]);
    expect(legalActions(result.game, []).map(a => a.id)).toEqual(['fold', 'call', 'wager:16000', 'wager:29000']);
    for (const control of [
      studyGame({ oopWager: '3', actor: '1', oopActed: true, lastFullRaise: '3', maxRaises: '0' }),
      studyGame({ oopWager: '0.5', actor: '1', oopActed: true, ipActed: true, oopStack: '0', lastFullRaise: '1' }),
      studyGame({ oopWager: '3', actor: '1', oopActed: true, ipStack: '3.1', lastFullRaise: '3' }),
    ]) expect(buildExpandedGame(control).game).toBe(control);
  });

  it('deduplicates equivalent sizing, skips under-minimum and clipped targets, and handles safe-integer totals', () => {
    const tiny = studyGame({ oopBet: '', ipBet: '', allIn: false, maxRaises: '0' });
    tiny.potBeforeStreet = 12;
    tiny.stacks = [100, 100];
    tiny.betting.minBet = tiny.lastFullRaise = 1;
    expect(buildExpandedGame(tiny).actions.filter(a => !a.path.length).map(a => [a.basisPoints, a.target]))
      .toEqual([[500, 1], [5000, 6], [15_000, 18]]);

    const shallow = studyGame({ oopBet: '', ipBet: '', oopStack: '6', ipStack: '6', minBet: '3', lastFullRaise: '3', allIn: false });
    expect(buildExpandedGame(shallow).game).toBe(shallow);
    shallow.betting.includeAllIn = true;
    expect(buildExpandedGame(shallow).game).toBe(shallow);

    const precise = studyGame({ oopBet: '', ipBet: '', allIn: false, maxRaises: '0' });
    precise.potBeforeStreet = 6_000_000_000_000_009;
    precise.stacks = [1_000_000_000_000_000, 1_000_000_000_000_000];
    const wider = buildExpandedGame(precise);
    expect(wider.actions[0]).toMatchObject({ basisPoints: 500, target: 300_000_000_000_000 });
    expect(legalActions(wider.game, []).slice(1).map(a => a.id))
      .toEqual(wider.actions.filter(a => !a.path.length).map(a => a.actionId));
  });

  it('keeps the diagnostic reference fixed after a single audited size is applied', () => {
    const fixtures = [studyGame(), studyGame({ oopBet: '', ipBet: '' }),
      studyGame({ oopWager: '3', actor: '1', oopActed: true, lastFullRaise: '3', maxRaises: '2' })];
    for (const input of fixtures) {
      const full = buildExpandedGame(input);
      for (const { actor, kind, basisPoints } of full.actions) {
        const size = { actor, kind, basisPoints };
        const revised = buildExpandedGame(input, [size]);
        expect(revised.additions).toEqual([size]);
        expect(buildExpandedGame(revised.game).game).toEqual(full.game);
      }
    }
  });

  it('keeps the diagnostic grid cap separate from the single-size editor recommendation', () => {
    const input = studyGame({ oopBet: '30%,60%,90%' });
    const full = buildExpandedGame(input);
    const highest = { ...full.actions.find(a => a.kind === 'bet' && a.actor === 0)!, gainBb: 2 };
    const eligible = { ...full.actions.find(a => a.kind === 'bet' && a.actor === 1)!, gainBb: 1 };
    const eligibleTie = { ...full.actions.find(a => a.kind === 'bet' && a.actor === 1 && a.basisPoints === 1000)!, gainBb: 1 };
    expect(recommendExpansion(input, [])).toMatchObject({ size: null, reason: 'no-legal-candidates' });
    expect(recommendExpansion(input, [{ ...eligible, gainBb: 1e-9 }])).toMatchObject({ size: null, reason: 'no-material-gain' });
    expect(recommendExpansion(input, [highest])).toMatchObject({ size: null, reason: 'grid-full' });
    expect(recommendExpansion(input, [eligibleTie, highest, eligible])).toEqual({
      size: { kind: 'bet', actor: 1, basisPoints: 500 }, opportunity: eligible, reason: null,
    });

    input.betting.streets[2].bets[0] = Array.from({ length: 16 }, (_, i) => ({ kind: 'to', chips: 1000 + i }));
    const capped = buildExpandedGame(input);
    expect(capped.game.betting.streets[2].bets[0]).toEqual(input.betting.streets[2].bets[0]);
    expect(capped.actions.every(a => a.path.length > 0)).toBe(true);
  });

  it('shortlists four eligible unique grid sizes using each size’s highest material gain', () => {
    const game = studyGame({ oopBet: '25%,50%,75%' });
    const audit = scoredAudit(game, action => {
      if (action.kind === 'bet' && action.actor === 0) return 10;
      if (action.kind === 'raise' && action.actor === 1) return action.target / 90_000;
      if (action.kind === 'raise') return 0.1;
      return action.basisPoints === 500 ? 1e-9 : 0.5;
    });
    const shortlist = expansionShortlist(game, audit.candidates.toReversed());
    expect(shortlist.map(({ actor, kind, basisPoints }) => [actor, kind, basisPoints])).toEqual([
      [1, 'raise', 10_000], [1, 'bet', 1000], [1, 'bet', 15_000], [1, 'raise', 5000],
    ]);
    for (const opportunity of shortlist.filter(action => action.kind === 'raise')) {
      const matching = buildExpandedGame(game).actions.filter(action => action.kind === 'raise' && action.actor === 1
        && action.basisPoints === opportunity.basisPoints);
      expect(matching.length).toBeGreaterThan(1);
      expect(opportunity.target).toBe(Math.max(...matching.map(action => action.target)));
    }
  });

  it('rejects a highly ranked size when re-solving makes the expanded reference score worse', () => {
    const game = studyGame();
    const audit = scoredAudit(game, action => action.kind === 'bet' && action.actor === 0 ? 1 / action.basisPoints : 0);
    const [highest, second, third] = expansionShortlist(game, audit.candidates);
    expect(selectExpansion(game, audit).opportunity).toEqual(highest);

    const trial = (size: ExpansionSize, expandedNashConvBb: number): RiverTrial => {
      const snapshot = { ...testSnapshot(game), gameKey: 'e'.repeat(64), strategyKey: 'f'.repeat(64) };
      return { size, snapshot, audit: { ...audit, baseGameKey: snapshot.gameKey, baseStrategyKey: snapshot.strategyKey, expandedNashConvBb } };
    };
    const worsening = trial(highest, audit.expandedNashConvBb + 0.01);
    const same = trial(second, audit.expandedNashConvBb);
    const lesserImprovement = trial(second, audit.expandedNashConvBb - 0.005);
    const improvement = trial(third, audit.expandedNashConvBb - 0.01);
    const wrongReference = trial(highest, audit.expandedNashConvBb - 0.05);
    wrongReference.audit.expandedStrategyKey = 'a'.repeat(64);
    const unqualified = trial(second, audit.expandedNashConvBb - 0.1);
    unqualified.snapshot.quality.qualified = false;
    expect(selectExpansion(game, audit, [wrongReference, unqualified])).toMatchObject({ reason: 'trials-unavailable' });
    expect(selectExpansion(game, audit, [worsening, same])).toMatchObject({ reason: 'no-improvement' });
    expect(selectExpansion(game, audit, [wrongReference, unqualified, worsening, lesserImprovement, improvement]).opportunity).toEqual(third);
  });

  it('keeps eligibility reasons when river trials are requested', () => {
    const game = studyGame({ oopBet: '25%,50%,75%' });
    expect(selectExpansion(game, scoredAudit(game, () => 0), [])).toMatchObject({ reason: 'no-material-gain' });
    const fullGrid = scoredAudit(game, action => action.kind === 'bet' && action.actor === 0 ? 0.1 : 0);
    expect(selectExpansion(game, fullGrid, [])).toMatchObject({ reason: 'grid-full' });
    expect(selectExpansion(game, { ...fullGrid, candidates: [] }, [])).toMatchObject({ reason: 'no-legal-candidates' });
  });

  it('proposes a bounded set of joint river menus, with both seats’ bets and raises', () => {
    const game = studyGame({ oopBet: '75%', ipBet: '75%' });
    const audit = scoredAudit(game, action => action.actor === 1 && action.kind === 'bet' ? 1 : 0.001);
    const shortlist = jointRiverShortlist(game, audit.candidates);
    expect(shortlist.length).toBeLessThanOrEqual(4);
    expect(shortlist[0]).toEqual([
      { actor: 0, kind: 'bet', basisPoints: 5000 }, { actor: 0, kind: 'bet', basisPoints: 15_000 },
      { actor: 1, kind: 'bet', basisPoints: 5000 }, { actor: 1, kind: 'bet', basisPoints: 15_000 },
      { actor: 0, kind: 'raise', basisPoints: 5000 }, { actor: 1, kind: 'raise', basisPoints: 5000 },
    ]);
    expect(jointRiverShortlist(game, audit.candidates.toReversed())).toEqual(shortlist);
    expect(jointRiverShortlist(game, scoredAudit(game, () => 0).candidates)).toEqual([]);
    expect(jointRiverShortlist(studyGame({ board: [0, 5, 10, 23] }), audit.candidates)).toEqual([]);
    const reference = buildExpandedGame(game).game;
    for (const sizes of shortlist) {
      const revised = applyExpansionBatch(game, sizes);
      expect(buildExpandedGame(revised).game).toEqual(reference);
      expect(revised.betting.streets[2].bets.every(grid => grid.length <= 3)).toBe(true);
    }
  });

  it('applies a jointly legal bet and raise atomically and rejects sets above the editor cap', () => {
    const empty = studyGame({ oopBet: '', ipBet: '' });
    const halfPotBet = { actor: 0, kind: 'bet', basisPoints: 5000 } as const;
    const halfPotRaise = { actor: 1, kind: 'raise', basisPoints: 5000 } as const;
    expect(referenceExpansionFits(empty, [halfPotRaise])).toBe(false);
    // A legal raise becomes reachable with the absent opening bet restored.
    const result = applyExpansionBatch(empty, [halfPotRaise, halfPotBet]);
    expect(legalActions(result, ['wager:10000']).map(action => action.id)).toEqual(['fold', 'call', 'wager:30000', 'wager:60000']);
    expect(referenceExpansionFits(empty, [halfPotBet, halfPotBet])).toBe(false);
    expect(referenceExpansionFits(empty, buildExpandedGame(empty).additions)).toBe(false);
    const fullGrid = studyGame({ oopBet: '25%,65%,75%' });
    expect(() => applyExpansionBatch(fullGrid, [halfPotBet])).toThrow('no longer fit');
  });

  it('can apply an entire expanded reference when each of its grids fits', () => {
    const game = studyGame({ oopBet: '75%', ipBet: '75%', minBet: '8', lastFullRaise: '8', maxRaises: '0' });
    const reference = buildExpandedGame(game);
    expect(reference.additions).toHaveLength(4);
    expect(referenceExpansionFits(game, reference.additions)).toBe(true);
    const same = applyExpansionBatch(game, reference.additions.toReversed());
    expect(same).toEqual(reference.game);
    expect(buildExpandedGame(same).actions).toEqual([]);
  });
});
