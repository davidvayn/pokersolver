'use client';

import { buildDeepSetupAsync } from '@/lib/postflop/deep-client';
import type { DeepSetupInput } from '@/lib/postflop/deep-setup-model';
import { studyBusy, type PostflopStudy, type StudyState } from '@/lib/postflop/session';
import { DeepSetup } from './DeepSetup';

interface Props {
  state: StudyState;
  study: PostflopStudy;
  initial?: Pick<DeepSetupInput, 'depth' | 'line'>;
  inline?: boolean;
  onLoad: (action: 'solve' | 'play' | 'load') => void;
}

/** A successful import replaces the prior game only if the user hasn't
 * edited the parent study or started another solve while the worker ran. */
export function StudyPreflop({ study, state, initial, inline, onLoad }: Props) {
  const prepare = async (input: DeepSetupInput, signal: AbortSignal) => {
    const result = await buildDeepSetupAsync(input, signal);
    signal.throwIfAborted();
    if (state !== study.getSnapshot()) throw new Error('The current spot changed. Apply the ranges again to replace it.');
    return result;
  };
  return (
    <DeepSetup
      inline={inline}
      loaded={state.deep}
      disabled={studyBusy(state)}
      initial={initial}
      build={prepare}
      onLoad={(result, heroSeat, action, initialization) => {
        if (state === study.getSnapshot() && study.loadDeepSpot(result, heroSeat, initialization)) onLoad(action);
      }}
    />
  );
}
