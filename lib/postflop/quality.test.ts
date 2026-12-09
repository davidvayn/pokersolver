import { describe, expect, it } from 'vitest';
import { DEFAULT_STUDY_TARGET, shouldCheckPolicy, STUDY_QUALITY_PRESETS } from './quality';
import { PostflopStudy } from './session';

describe('interactive solve quality', () => {
  it('checks fast early convergence without changing later bounded intervals', () => {
    expect(Array.from({length: 130}, (_, i) => i).filter(i => shouldCheckPolicy(i)))
      .toEqual([1,8,16,24,32,48,64,96,128]);
    expect(Array.from({length: 130}, (_, i) => i).filter(i => shouldCheckPolicy(i, true)))
      .toEqual([12,16,24,32,48,64,96,128]);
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
