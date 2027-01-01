import * as portable from './pkg/postflop_core.js';
import { prepareDecisionReplay, replayDecision } from './decision-worker-core';
import type { DecisionReplayRequest, DecisionReplayResponse } from './decision-worker-core';

const worker = self as unknown as DedicatedWorkerGlobalScope;
worker.onmessage = async ({ data }: MessageEvent<DecisionReplayRequest>) => {
  if (data?.schemaVersion !== 1 || !Number.isSafeInteger(data.jobId) || data.jobId <= 0 || !data.input?.snapshot) return;
  worker.onmessage = null;
  const { jobId, input } = data;
  const identity = { schemaVersion: 1 as const, jobId, gameKey: input.snapshot.gameKey, strategyKey: input.snapshot.strategyKey };
  const send = (reply: DecisionReplayResponse) => worker.postMessage(reply);
  try {
    const { memory } = await portable.default();
    const prepared = prepareDecisionReplay(input, portable);
    const progress = (iterations: number, maximumIterations: number) => send({ ...identity, kind: 'progress', iterations, maximumIterations });
    if (prepared.lanes) {
      const threaded = await import('./pkg-threaded/postflop_core.js');
      const initialized = await threaded.default();
      await threaded.initThreadPool(prepared.lanes - 1);
      const observations = replayDecision(input, prepared, threaded, initialized.memory, progress);
      send({ ...identity, kind: 'complete', observations });
    } else {
      const observations = replayDecision(input, prepared, portable, memory, progress);
      send({ ...identity, kind: 'complete', observations });
    }
  } catch (error) {
    const reason = (error instanceof Error ? error.message : String(error)) || 'The decision replay failed.';
    send({ ...identity, kind: 'unavailable', reason });
  }
};
