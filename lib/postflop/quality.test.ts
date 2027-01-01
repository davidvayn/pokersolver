import { describe, expect, it } from 'vitest';
import { DEEP_QUALITY_PRESETS, DEFAULT_STUDY_TARGET, nextDenseCheck, nextRunoutCheck, runoutChecks, runoutSchedule, shouldCheckPolicy, STUDY_QUALITY_PRESETS, useSeededFlopSchedule, useCompactFlopSchedule, useWideFlopSchedule } from './quality';
import { buildDeepSetup } from './deep-setup';
import { benchmarkGame } from './fixtures';
import { buildFullRangeExpansion } from './full-range-expansion';
import { PostflopStudy } from './session';
import type { PostflopGameSpec } from './types';

describe('interactive solve quality', () => {
  it('checks fast early convergence without changing later bounded intervals', () => {
    expect(Array.from({length: 130}, (_, i) => i).filter(i => shouldCheckPolicy(i)))
      .toEqual([1,8,16,24,32,48,64,96,128]);
    expect(Array.from({length: 130}, (_, i) => i).filter(i => shouldCheckPolicy(i, true)))
      .toEqual([12,16,24,32,48,64,96,128]);
    expect(Array.from({length: 258}, (_, i) => i).filter(i => shouldCheckPolicy(i, true, true)))
      .toEqual([64,128,192,256]);
  });
  it('selects the wide schedule only for deep all-in flops with two live wide ranges', () => {
    const game = benchmarkGame('flop-rainbow');
    const hands = Array.from({length: 16}, (_, comboKey) => ({comboKey, weight: 1}));
    game.ranges = [hands, hands];
    game.board = [48,37,22];
    game.betting.includeAllIn = true;
    game.stacks = [20000, 100000]; game.potBeforeStreet = 2000; game.streetBets = [0,0];
    expect(useWideFlopSchedule(game)).toBe(true);
    expect(useWideFlopSchedule({...game, board: [...game.board, 10]})).toBe(false);
    expect(useWideFlopSchedule({...game, betting: {...game.betting, includeAllIn: false}})).toBe(false);
    expect(useWideFlopSchedule({...game, streetBets: [0,1]})).toBe(false);
    expect(useWideFlopSchedule({...game, stacks: [100000,19999]})).toBe(false);
    const short = [...hands.slice(1), {comboKey: 0, weight: 0}, {comboKey: 1323, weight: 1}];
    expect(useWideFlopSchedule({...game, ranges: [short, hands]})).toBe(false);
    expect(useWideFlopSchedule({...game, ranges: [hands, short]})).toBe(false);
  });
  it('checks a nearly qualified runout policy sooner without moving the target', () => {
    const check = (nashConvBb: number) => nextRunoutCheck(128, { nashConvBb, requestedTargetBb: 0.01 });
    expect(check(0.0105)).toBe(144);
    expect(check(0.012)).toBe(160);
    expect(check(0.02)).toBe(192);
  });
  it('selects a versioned table schedule by the larger live range', () => {
    expect([32, 33, 128, 129, 256, 257].map(runoutSchedule)).toEqual([
      'wide-flop-runout', 'wide-flop-dense', 'wide-flop-dense',
      'wide-flop-extended', 'wide-flop-extended', null,
    ]);
  });
  it('tries batched training for large Standard flops with two eligible live ranges and one river bet per seat', () => {
    const game = benchmarkGame('flop-rainbow');
    game.board = [48, 37, 22];
    game.potBeforeStreet = 2_000;
    game.streetBets = [0, 0];
    game.stacks = [100_000, 100_000];
    game.betting.maxRaises = 0;
    game.betting.includeAllIn = true;
    game.betting.minBet = 1000;
    const ordinary = { kind: 'to', chips: 1_000 } as const;
    game.betting.streets[2].bets = [[ordinary], [ordinary]];
    const hands = Array.from({ length: 257 }, (_, comboKey) => ({ comboKey, weight: 1 }));
    const ignored = [{ comboKey: 129, weight: 0 }, { comboKey: 1323, weight: 1 }];
    const narrow = hands.slice(0, 64);
    const wide = [...hands.slice(0, 128), ...ignored];
    game.ranges = [narrow, wide];
    const select = (changes: Partial<PostflopGameSpec> = {}, target = 0.005, cells = 10_000_000) =>
      useSeededFlopSchedule({ ...game, ...changes }, { comboActionCellsUpperBound: cells, workerThreads: 10 }, target);

    expect(select()).toBe(true);
    expect(select({ ranges: [wide, narrow] })).toBe(true);
    expect(select({ ranges: [[...hands.slice(0, 63), ...ignored], wide] })).toBe(false);
    expect(select({ ranges: [wide, hands.slice(0, 63)] })).toBe(false);
    // Both ranges must qualify for the same path after zeroes and blockers.
    const medium = [...hands.slice(0, 32), ...ignored];
    const mediumPair: PostflopGameSpec['ranges'] = [medium, hands.slice(0, 63)];
    expect(select({ ranges: mediumPair }, 0.005, 8_000_000)).toBe(true);
    expect(select({ ranges: mediumPair }, 0.005, 7_999_999)).toBe(false);
    expect(select({ ranges: [hands.slice(0, 31), medium] })).toBe(false);
    expect(select({ ranges: [hands.slice(0, 64), medium] })).toBe(false);
    expect(select({ ranges: mediumPair }, 0.01)).toBe(false);
    expect(select({ ranges: mediumPair }, 0.001)).toBe(false);
    // Combo 231 is the first hand containing board card 22.
    const extended = [...hands.slice(0, 231), ...hands.slice(253),
      ...Array.from({ length: 22 }, (_, i) => ({ comboKey: 300 + i, weight: 1 }))];
    expect(select({ ranges: [hands.slice(0, 129), wide] })).toBe(true);
    expect(select({ ranges: [narrow, extended.slice(0, 256)] })).toBe(true);
    expect(select({ ranges: [extended, narrow] })).toBe(false);
    expect(select({ ranges: [narrow, extended] })).toBe(false);
    expect(select({}, 0.005, 9_999_999)).toBe(false);
    expect(select({}, 0.001)).toBe(false);
    expect(select({}, 0.01)).toBe(false);
    expect(select({ stacks: [19_999, 100_000] })).toBe(false);
    expect(select({ board: [...game.board, 50] })).toBe(false);
    expect(select({ betting: { ...game.betting, maxRaises: 1 } })).toBe(false);
    expect(select({ betting: { ...game.betting, maxRaises: null } })).toBe(false);
    expect(select({ betting: { ...game.betting, includeAllIn: false } })).toBe(false);

    expect(useSeededFlopSchedule(game, { comboActionCellsUpperBound: 10_000_000, workerThreads: 0 }, 0.005)).toBe(false);
    game.betting.streets[2].bets = [[ordinary], [{kind: 'to', chips: 999}]];
    expect(select()).toBe(false);
    game.betting.streets[2].bets = [[ordinary], [{kind: 'to', chips: 100_000}]];
    expect(select()).toBe(false);
    game.betting.streets[2].bets = [[ordinary], []];
    expect(select()).toBe(false);
    game.betting.streets[2].bets = [[ordinary, { kind: 'to', chips: 2_000 }], [ordinary]];
    expect(select()).toBe(false);
  });
  it('checks medium seeded flops earlier near Standard and bounds the next check after a miss', () => {
    const checks = runoutChecks({ maximumPrivateRows: 32, comboActionCellsUpperBound: 9_549_568 },
      0.005, 'wide-flop-seeded');
    const next = (nashConvBb: number) => checks.next(checks.first, { nashConvBb, requestedTargetBb: 0.01 });
    expect(checks.first).toBe(160);
    expect(next(0.0130416)).toBe(184);
    expect(next(0.0118108)).toBe(176);
    expect(next(0.01001)).toBe(164);
    expect(next(1)).toBe(256);
  });
  it('reserves the longer first interval for large dense plans at Standard or tighter', () => {
    const check = (maximumPrivateRows: number, target = 0.005, cells = 10_000_000) =>
      runoutChecks({ maximumPrivateRows, comboActionCellsUpperBound: cells }, target);
    const regular = { first: 64, next: nextRunoutCheck };
    const dense = { first: 128, next: nextDenseCheck };
    expect(check(32)).toEqual(regular);
    expect(check(33)).toEqual(dense);
    expect(check(128, 0.001)).toEqual(dense);
    expect(check(129)).toEqual(dense);
    expect(check(256)).toEqual(dense);
    expect(check(257)).toEqual(regular);
    expect(check(64, 0.005, 9_999_999)).toEqual(regular);
    expect(check(64, 0.01)).toEqual(regular);
    expect(check(64, 0.02)).toEqual(regular);
  });
  it('admits Standard compact flops from 257 through 1176 live hands with at least 64 per player', () => {
    const game = benchmarkGame('flop-stress-deep-full');
    game.betting.maxRaises = 0;
    const [bets] = game.betting.streets[2].bets;
    game.betting.streets[2].bets = [[bets[0]], [bets[0]]];
    const select = (first: number, second: number, target = 0.005, cells = 10_000_000) => {
      const ranges = [game.ranges[0].slice(0, first), game.ranges[1].slice(0, second)] as PostflopGameSpec['ranges'];
      // Neither a zero-weight hand nor a hand containing 2c can make up 64 live rows.
      if (second === 63) ranges[1].push({ ...game.ranges[1].at(-1)!, weight: 0 }, { comboKey: 0, weight: 1 });
      return useCompactFlopSchedule({ ...game, ranges }, {
        maximumPrivateRows: Math.max(first, second), comboActionCellsUpperBound: cells,
      }, target);
    };
    expect(select(256, 64)).toBe(false);
    expect(select(257, 64)).toBe(true);
    expect(select(64, 257)).toBe(true);
    expect(select(512, 512)).toBe(true);
    expect(select(768, 768)).toBe(true);
    expect(select(1176, 1176)).toBe(true);
    expect(select(1177, 1176)).toBe(false);
    expect(select(1176, 63)).toBe(false);
    expect(select(63, 1176)).toBe(false);
    expect(select(1176, 1176, 0.001)).toBe(false);
    expect(select(1176, 1176, 0.005, 9_999_999)).toBe(false);
  });
  it('admits raised chart flops with uneven ranges, low SPR and tighter targets', () => {
    const game = benchmarkGame('flop-rainbow');
    game.board = [48, 37, 22];
    game.stacks = [40_000, 40_000];
    game.potBeforeStreet = 120_000;
    game.betting.maxRaises = 1;
    game.betting.includeAllIn = true;
    const pot = (basisPoints: number) => ({ kind: 'pot', basisPoints } as const);
    game.betting.streets = [
      { bets: [[pot(1000), pot(3300)], [pot(1000), pot(3300)]], raises: [[pot(1000)], [pot(1000)]] },
      { bets: [[pot(5000)], [pot(5000)]], raises: [[], []] },
      { bets: [[pot(7500)], [pot(7500)]], raises: [[], []] },
    ];
    const hands = Array.from({ length: 130 }, (_, comboKey) => ({ comboKey, weight: 1 }));
    game.ranges = [hands, hands.slice(0, 18)];
    const select = (target = 0.005) => useCompactFlopSchedule(game,
      { maximumPrivateRows: 130, comboActionCellsUpperBound: 9_952_556 }, target);

    expect(select()).toBe(true);
    expect(select(0.001)).toBe(true);
    expect(select(0.01)).toBe(false);
    game.betting.streets[1].raises[0].push(pot(5000));
    expect(select()).toBe(false);
  });
  it('admits the chart single-raised pot with an explicit shove and raise-free continuation', () => {
    const game = benchmarkGame('flop-rainbow');
    game.stacks = [197_500, 197_500];
    game.potBeforeStreet = 5000;
    game.betting.maxRaises = 1;
    game.betting.includeAllIn = false;
    const pot = (basisPoints: number) => ({ kind: 'pot', basisPoints } as const);
    const shove = { kind: 'to', chips: 197_500 } as const;
    game.betting.streets = [
      { bets: [[pot(3300), pot(15_000), shove], [pot(3300), pot(15_000), shove]],
        raises: [[pot(3333), shove], [pot(3333), shove]] },
      { bets: [[pot(5000), shove], [pot(5000), shove]], raises: [[], []] },
      { bets: [[pot(7500), shove], [pot(7500), shove]], raises: [[], []] },
    ];
    const select = () => useCompactFlopSchedule(game,
      { maximumPrivateRows: 993, comboActionCellsUpperBound: 823_000_000 }, 0.005);

    expect(select()).toBe(true);
    game.betting.streets[2].bets[0].pop();
    expect(select()).toBe(false);
  });
  it.each(['wide-flop-seeded', 'wide-flop-compact', 'wide-flop-accelerated'] as const)('starts %s checks early and bounds the next check after a miss', schedule => {
    const checks = runoutChecks({ maximumPrivateRows: 128, comboActionCellsUpperBound: 38_198_272 }, 0.005, schedule);
    const next = (at: number, nashConvBb: number) => checks.next(at, { nashConvBb, requestedTargetBb: 0.01 });
    expect(checks.first).toBe(112);
    expect(next(112, 0.01001)).toBe(116);
    expect(next(112, 0.013073)).toBe(136);
    expect(next(128, 0.019747)).toBe(196);
    expect(next(196, 0.01001)).toBe(200);
    expect(next(196, 1)).toBe(292);
  });
  it.each([[512, 100], [513, 108], [1024, 108], [1025, 116], [1176, 116]])(
    'checks priority training at %i hands and continues after a near miss', (maximumPrivateRows, first) => {
      const checks = runoutChecks(
        { maximumPrivateRows, comboActionCellsUpperBound: 350_946_624 }, 0.005, 'wide-flop-priority',
      );
      expect(checks.first).toBe(first);
      expect(checks.next(first, { nashConvBb: 0.01001, requestedTargetBb: 0.01 })).toBe(first + 4);
    },
  );
  it.each([
    ['wide-flop-adaptive', 88, 100, 108],
    ['wide-flop-selective', 88, 98, 106],
    ['wide-flop-cycle', 88, 98, 106],
  ] as const)('checks %s at the measured widths and bounds the delay after a miss', (schedule, lo, mid, hi) => {
    for (const [maximumPrivateRows, first] of [
      [257, lo], [512, lo], [513, mid], [1024, mid], [1025, hi], [1176, hi],
    ]) {
      const checks = runoutChecks(
        { maximumPrivateRows, comboActionCellsUpperBound: 350_946_624 }, 0.005, schedule,
      );
      const next = (nashConvBb: number) => checks.next(first, { nashConvBb, requestedTargetBb: 0.01 });
      expect(checks.first, String(maximumPrivateRows)).toBe(first);
      expect(next(0.01001)).toBe(first + 4);
      expect(next(1)).toBe(first + 96);
    }
  });
  it.each(['wide-flop-selective', 'wide-flop-cycle'] as const)(
    'checks small short-stack chart games early under %s and retains the normal backstop', schedule => {
      const input = { depth: 100, line: 'fiveBet', board: 'Ac Jd 7h' } as const;
      const { game } = buildDeepSetup({ ...input, expanded: true });
      const plan = { maximumPrivateRows: 130, comboActionCellsUpperBound: 9_952_556 };
      const checks = runoutChecks(plan, DEFAULT_STUDY_TARGET, schedule, game);

      expect(checks.first).toBe(32);
      expect(checks.next(32, { nashConvBb: 0.601, requestedTargetBb: 0.6 })).toBe(36);
      expect(checks.next(32, { nashConvBb: 12, requestedTargetBb: 0.6 })).toBe(88);
      expect(checks.next(88, { nashConvBb: 12, requestedTargetBb: 0.6 })).toBe(184);

      const { game: compact } = buildDeepSetup(input);
      expect(runoutChecks(plan, DEFAULT_STUDY_TARGET, schedule, compact).first).toBe(88);
      expect(runoutChecks(plan, 0.001, schedule, game).first).toBe(88);
      expect(runoutChecks({ ...plan, comboActionCellsUpperBound: 10_000_001 }, DEFAULT_STUDY_TARGET, schedule, game).first).toBe(88);
      expect(runoutChecks({ ...plan, maximumPrivateRows: 257 }, DEFAULT_STUDY_TARGET, schedule, game).first).toBe(88);
    },
  );
  it.each([[100, 'fourBet'], [200, 'fiveBet']] as const)(
    'skips the unsuccessful first check on the narrow %i BB %s chart', (depth, line) => {
      const { game } = buildDeepSetup({ depth, line, board: 'Ac Jd 7h', expanded: true });
      const plan = { maximumPrivateRows: 144, comboActionCellsUpperBound: 48_000_000 };
      const checks = runoutChecks(plan, DEFAULT_STUDY_TARGET, 'wide-flop-cycle', game);
      expect(checks.first).toBe(104);
      expect(checks.next(104, { nashConvBb: 1.01, requestedTargetBb: 1 })).toBe(108);
      expect(runoutChecks(plan, 0.001, 'wide-flop-cycle', game).first).toBe(88);
      expect(runoutChecks(plan, DEFAULT_STUDY_TARGET, 'wide-flop-selective', game).first).toBe(88);
      expect(runoutChecks({ ...plan, maximumPrivateRows: 257 }, DEFAULT_STUDY_TARGET, 'wide-flop-cycle', game).first).toBe(88);
    },
  );
  it.each([
    [100, 'fourBet', 144, 92], [100, 'threeBet', 324, 124],
    [200, 'fiveBet', 120, 108], [200, 'fourBet', 156, 104],
  ] as const)('paces complete active checks for %i BB %s', (depth, line, maximumPrivateRows, first) => {
    const { game } = buildDeepSetup({ depth, line, board: 'Ac Jd 7h', expanded: true });
    const plan = { maximumPrivateRows, comboActionCellsUpperBound: 300_000_000 };
    const checks = runoutChecks(plan, DEFAULT_STUDY_TARGET, 'wide-flop-active', game);
    expect(checks.first).toBe(first);
    expect(checks.next(first, { nashConvBb: 1.01, requestedTargetBb: 1 })).toBe(first + 4);
  });
  it.each([
    [100, 'wide-flop-cycle', 110], [200, 'wide-flop-selective', 170],
  ] as const)('avoids an early failed check on the wide %i BB single-raised game', (depth, schedule, first) => {
    const { game } = buildDeepSetup({ depth, line: 'single', board: 'Ac Jd 7h', expanded: true });
    const plan = { maximumPrivateRows: 948, comboActionCellsUpperBound: 658_058_997 };
    const checks = runoutChecks(plan, DEFAULT_STUDY_TARGET, schedule, game);
    expect(checks.first).toBe(first);
    expect(checks.next(first, { nashConvBb: 1.01, requestedTargetBb: 1 })).toBe(first + 4);
    expect(runoutChecks(plan, 0.001, schedule, game).first).toBe(98);
  });
  it('keeps the ordinary check for a wider 25 BB single-raised pot', () => {
    const input = { depth: 100, line: 'single', board: 'Ac Jd 7h' } as const;
    const { game: root } = buildDeepSetup(input);
    const { game } = buildFullRangeExpansion({ ...root, stacks: [22_500, 22_500] });
    const plan = { maximumPrivateRows: 948, comboActionCellsUpperBound: 200_000_000 };
    expect(runoutChecks(plan, DEFAULT_STUDY_TARGET, 'wide-flop-cycle', game).first).toBe(98);
  });
  it.each([
    [100, 'fiveBet', 130, 24], [100, 'fourBet', 144, 92], [200, 'fourBet', 156, 104],
    [100, 'threeBet', 324, 120], [200, 'threeBet', 354, 144],
    [100, 'single', 948, 108], [200, 'single', 993, 160],
  ] as const)('checks both best responses after learned refinement for %i BB %s', (depth, line, maximumPrivateRows, first) => {
    const { game } = buildDeepSetup({ depth, line, board: 'Ac Jd 7h', expanded: true });
    const plan = { maximumPrivateRows, comboActionCellsUpperBound: 300_000_000 };
    const checks = runoutChecks(plan, DEFAULT_STUDY_TARGET, 'wide-flop-learned', game);
    expect(checks.first).toBe(first);
    expect(checks.next(first, { nashConvBb: 1.01, requestedTargetBb: 1 })).toBe(first + 4);
  });
  it.each([
    [100, 'fiveBet', 130, 24, 8], [100, 'fourBet', 144, 92, 32], [200, 'fourBet', 156, 104, 32],
    [100, 'threeBet', 324, 116, 32], [200, 'threeBet', 354, 140, 32],
    [100, 'single', 948, 108, 32], [200, 'single', 993, 168, 32],
  ] as const)('limits the wait after a missed conditioned check at %i BB %s', (depth, line, maximumPrivateRows, first, maxDelay) => {
    const { game } = buildDeepSetup({ depth, line, board: 'Ac Jd 7h', expanded: true });
    const plan = { maximumPrivateRows, comboActionCellsUpperBound: 300_000_000 };
    const checks = runoutChecks(plan, DEFAULT_STUDY_TARGET, 'wide-flop-conditioned', game);
    expect(checks.first).toBe(first);
    expect(checks.next(first, { nashConvBb: 1.01, requestedTargetBb: 1 })).toBe(first + 4);
    expect(checks.next(first, { nashConvBb: 20, requestedTargetBb: 1 })).toBe(first + maxDelay);
  });
  it('bounds the delay between expensive dense checks, including a near miss', () => {
    const next = (nashConvBb: number) => nextDenseCheck(128, { nashConvBb, requestedTargetBb: 0.01 });
    expect(next(0.01001)).toBe(136);
    expect(next(0.020251)).toBe(208);
    expect(next(0.020785)).toBe(216);
    expect(next(1)).toBe(224);
  });
  it('defaults to Standard and reserves looser targets for custom studies', () => {
    const transport = {start() {}, live() {}, endLive() {}, view() {}, audit() {}, activatePolicy() {}, cancelAudit() { return false; }, cancel() {}, dispose() {}};
    const study = new PostflopStudy(transport);
    expect(study.getSnapshot().options.targetPotFraction).toBe(DEFAULT_STUDY_TARGET);
    expect(DEFAULT_STUDY_TARGET).toBe(0.005);
    expect(DEEP_QUALITY_PRESETS.map(p => Number(p.value))).toEqual([0.005, 0.001, 0.0001]);
    expect(STUDY_QUALITY_PRESETS.some(p => Number(p.value) === 0.02)).toBe(true);
    study.edit({}, 'turn', {targetPotFraction: 0.001});
    study.setStreet('flop');
    expect(study.getSnapshot().options.targetPotFraction).toBe(0.001);
    study.dispose();
  });
});
