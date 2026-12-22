import { describe, expect, it } from 'vitest';
import { DEFAULT_STUDY_TARGET, nextDenseCheck, nextRunoutCheck, runoutChecks, runoutSchedule, shouldCheckPolicy, STUDY_QUALITY_PRESETS, useWideFlopSchedule } from './quality';
import { benchmarkGame } from './fixtures';
import { PostflopStudy } from './session';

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
  it('bounds the delay between expensive dense checks, including a near miss', () => {
    const next = (nashConvBb: number) => nextDenseCheck(128, { nashConvBb, requestedTargetBb: 0.01 });
    expect(next(0.01001)).toBe(136);
    expect(next(0.020251)).toBe(208);
    expect(next(0.020785)).toBe(216);
    expect(next(1)).toBe(224);
  });
  it('starts a new study at an explicitly selectable quick tolerance', () => {
    const transport = {start() {}, view() {}, cancel() {}, dispose() {}};
    const study = new PostflopStudy(transport);
    expect(study.getSnapshot().options.targetPotFraction).toBe(DEFAULT_STUDY_TARGET);
    expect(DEFAULT_STUDY_TARGET).toBe(0.02);
    expect(STUDY_QUALITY_PRESETS.some(p => Number(p.value) === 0.005)).toBe(true);
    study.edit({}, 'turn', {targetPotFraction: 0.001});
    study.setStreet('flop');
    expect(study.getSnapshot().options.targetPotFraction).toBe(0.001);
    study.dispose();
  });
});
