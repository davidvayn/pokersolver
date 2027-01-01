import { assessDecisionCheck, DECISION_MIN_CHECKPOINTS } from './decision-check';
import type { DecisionCheck } from './decision-check';
import { decisionReplayLimits } from './decision-worker-core';
import type { DecisionReplayInput, DecisionReplayRequest, DecisionReplayResponse } from './decision-worker-core';
import { requireData, validatePinnedSnapshot, validateSnapshot, validateView } from './protocol';
import type { RiverView } from './types';

export interface DecisionCheckInput extends DecisionReplayInput {
  baselineView?: RiverView;
}

export type DecisionCheckUpdate =
  | { kind: 'starting' | 'cancelled' }
  | { kind: 'progress'; iterations: number; maximumIterations: number }
  | { kind: 'complete'; result: DecisionCheck }
  | { kind: 'unavailable'; reason: string };

type Port = Pick<Worker, 'postMessage' | 'terminate' | 'onmessage' | 'onerror' | 'onmessageerror'>;
interface ActiveCheck {
  worker?: Port;
  timer?: ReturnType<typeof setTimeout>;
  update: (event: DecisionCheckUpdate) => void;
}

let nextJobId = 1;

function createDecisionWorker() {
  return new Worker(new URL('./decision-worker.ts', import.meta.url), { type: 'module' });
}

/** Owns a single temporary worker. Cancelling a check terminates the replay,
 * while the study worker can keep serving views and recording live decisions. */
export class DecisionCheckClient {
  private active: ActiveCheck | null = null;

  constructor(private factory: () => Port = createDecisionWorker) {}

  start(value: DecisionCheckInput, update: ActiveCheck['update']) {
    this.cancel();
    const check: ActiveCheck = { update };
    this.active = check;
    update({ kind: 'starting' });
    if (this.active !== check) return;

    const unavailable = (reason: string) => this.finish(check, { kind: 'unavailable', reason });
    try {
      const { baselineView, ...input } = structuredClone(value);
      const { snapshot, game, path, actor, comboKey } = input;
      const limits = decisionReplayLimits(input);
      if (baselineView) {
        validateView(baselineView, game, snapshot, path);
        requireData(baselineView.state.phase === 'decision' && baselineView.state.toAct === actor &&
          baselineView.rows.some(row => row.comboKey === comboKey), 'decision check baseline selection');
      }
      const jobId = nextJobId++;
      const worker = this.factory();
      check.worker = worker;
      let lastIteration = 0;
      worker.onmessage = ({ data }: MessageEvent<DecisionReplayResponse>) => {
        if (this.active !== check) return;
        try {
          requireData(Number.isSafeInteger(data?.jobId) && data.jobId > 0, 'decision check job identity');
          if (data.jobId !== jobId) return;
          requireData(data.schemaVersion === 1 && data.gameKey === snapshot.gameKey && data.strategyKey === snapshot.strategyKey,
            'decision check strategy identity');
          if (data.kind === 'progress') {
            requireData(Number.isSafeInteger(data.iterations) && data.iterations >= lastIteration &&
              data.maximumIterations === limits.maximumIterations && data.iterations <= data.maximumIterations,
              'decision check progress');
            lastIteration = data.iterations;
            update({ kind: 'progress', iterations: data.iterations, maximumIterations: data.maximumIterations });
          } else if (data.kind === 'complete') {
            const { observations } = data;
            requireData(Array.isArray(observations) && observations.length >= 1 && observations.length <= DECISION_MIN_CHECKPOINTS,
              'decision check observations');
            let previous = 0;
            const keys = new Set<string>();
            for (const { snapshot: observed, view } of observations) {
              validateSnapshot(observed, game, limits.options, true);
              requireData(observed.gameKey === snapshot.gameKey && observed.algorithm === snapshot.algorithm &&
                observed.warmStart === undefined && observed.iterations <= limits.maximumIterations && observed.iterations > previous &&
                (observed.iterations - snapshot.iterations) % limits.interval === 0 && !keys.has(observed.strategyKey),
                'decision check observation identity');
              if (previous === 0) validatePinnedSnapshot(observed, snapshot);
              validateView(view, game, observed, path);
              requireData(view.state.phase === 'decision' && view.state.toAct === actor && view.rows.some(row => row.comboKey === comboKey),
                'decision check observation selection');
              previous = observed.iterations;
              keys.add(observed.strategyKey);
            }
            if (baselineView) observations[0] = { snapshot, view: baselineView };
            const result = assessDecisionCheck({ path, actor, comboKey }, observations);
            this.finish(check, { kind: 'complete', result });
          } else {
            requireData(data.kind === 'unavailable' && typeof data.reason === 'string' && data.reason.trim().length > 0,
              'decision check reply');
            unavailable(data.reason);
          }
        } catch (error) {
          unavailable(error instanceof Error ? error.message : String(error));
        }
      };
      worker.onerror = event => unavailable(event.message || 'The decision check worker failed.');
      worker.onmessageerror = () => unavailable('The decision check worker reply could not be read.');
      const deadline = limits.extended ? { ms: 300_000, label: '5-minute' } : { ms: 30_000, label: '30-second' };
      check.timer = setTimeout(() => unavailable(`The decision check reached its ${deadline.label} replay limit.`), deadline.ms);
      worker.postMessage({ schemaVersion: 1, jobId, input } satisfies DecisionReplayRequest);
    } catch (error) {
      unavailable(error instanceof Error ? error.message : String(error));
    }
  }

  cancel() {
    if (this.active) this.finish(this.active, { kind: 'cancelled' });
  }

  private finish(check: ActiveCheck, event: DecisionCheckUpdate) {
    if (this.active !== check) return;
    this.active = null;
    clearTimeout(check.timer);
    check.worker?.terminate();
    check.update(event);
  }
}
