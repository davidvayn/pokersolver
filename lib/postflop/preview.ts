import { validateSolverPlan, type SolverPlan } from './backend';
import { createStudyWorker } from './client';
import { validateActions } from './protocol';
import type { CoreAction, FlopInitialization, PostflopGameSpec, RiverOptions, RiverResponse } from './types';

export interface PreviewRequest {
  schemaVersion: 1;
  jobId: number;
  kind: 'preview';
  game: PostflopGameSpec;
  options: RiverOptions;
  initialization?: FlopInitialization;
}

export type PreviewReply =
  | { schemaVersion: 1; jobId: number; kind: 'plan'; plan: SolverPlan; rootActions: CoreAction[] }
  | Extract<RiverResponse, { kind: 'error' }>;

export type GamePreview = SolverPlan & { rootActions: CoreAction[] };

/** A single-use worker keeps an edited draft independent of any running study. */
export async function previewGame(game: PostflopGameSpec, options: RiverOptions, signal: AbortSignal, initialization?: FlopInitialization): Promise<GamePreview> {
  signal.throwIfAborted();
  const worker = createStudyWorker();
  let cleanup = () => {};
  try {
    return await new Promise<GamePreview>((resolve, reject) => {
      const abort = () => reject(signal.reason);
      signal.addEventListener('abort', abort);
      // Only the disposable estimate has a deadline. A solve can continue
      // past ten seconds and always does its own mandatory budget check.
      const timer = setTimeout(() => reject(new Error('Memory preview timed out')), 10_000);
      cleanup = () => {
        clearTimeout(timer);
        signal.removeEventListener('abort', abort);
      };
      worker.onerror = event => { event.preventDefault(); reject(new Error(event.message || 'Memory preview failed')); };
      worker.onmessageerror = () => reject(new Error('Unreadable memory preview'));
      worker.onmessage = ({ data }: MessageEvent<PreviewReply>) => {
        try {
          if (data?.schemaVersion !== 1 || data.jobId !== 1) throw new Error('Invalid memory preview identity');
          if (data.kind === 'error') throw new Error(data.message);
          if (data.kind !== 'plan' || data.plan?.memoryBudgetBytes !== options.memoryBudgetBytes) {
            throw new Error('Invalid memory preview or changed budget');
          }
          validateActions(data.rootActions);
          if (!data.rootActions.length) throw new Error('Missing opening actions');
          const plan = validateSolverPlan(data.plan, data.plan.workerThreads);
          resolve({ ...plan, rootActions: data.rootActions });
        } catch (error) { reject(error); }
      };
      worker.postMessage({ schemaVersion: 1, jobId: 1, kind: 'preview', game, options, ...(initialization && { initialization }) } satisfies PreviewRequest);
    });
  } finally {
    cleanup();
    worker.terminate();
  }
}
