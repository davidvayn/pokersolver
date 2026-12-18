import type { PostflopGameSpec, RiverOptions, RiverRequest, RiverResponse, RiverSnapshot } from './types';
import { isKey, requireData, validateCheckpoint, validateRuntime, validateSnapshot, validateView, validPath } from './protocol';

type Port = Pick<Worker, 'postMessage' | 'terminate' | 'onmessage' | 'onerror' | 'onmessageerror'>;
export type RiverUpdate = RiverResponse | { kind: 'starting' | 'overrun' | 'cancelled'; jobId: number };
let nextJob = 1;

export function createStudyWorker() {
  return new Worker(new URL('./worker.ts', import.meta.url), { type: 'module' });
}

/** Browser lifecycle seam: true cancellation destroys the entire worker/WASM
 * instance, not just a callback. Completed workers retain one immutable policy. */
export class RiverClient {
  private worker: Port | null = null;
  private timer: ReturnType<typeof setTimeout> | null = null;
  private job = 0;
  private key: string | null = null;
  private snapshot: RiverSnapshot | null = null;
  private request = 0;
  private pending: { path: string[]; restore: boolean } | null = null;
  private lastIteration = 0;
  private update: ((event: RiverUpdate) => void) | null = null;
  constructor(private factory: () => Port = createStudyWorker) {}
  start(game: PostflopGameSpec, options: RiverOptions, update: (event: RiverUpdate) => void) {
    this.cancel(); this.job = nextJob++; this.key = null; this.snapshot = null; this.request = 0; this.pending = null; this.lastIteration = 0; this.update = update;
    const job = this.job;
    update({ kind: 'starting', jobId: job });
    try {
      const worker = this.factory(); this.worker = worker;
      worker.onmessage = (event: MessageEvent<RiverResponse>) => {
        if (this.worker !== worker) return;
        if (!Number.isSafeInteger(event.data?.jobId) || event.data.jobId <= 0) { this.fail('Unreadable postflop worker response'); return; }
        if (event.data.jobId !== job) return;
        const message = event.data;
        try {
          requireData(message.schemaVersion === 1 && ['progress', 'complete', 'view', 'error'].includes(message.kind), 'worker message');
          if (message.kind === 'view' || message.kind === 'error' && message.requestId !== undefined) {
            requireData(Number.isSafeInteger(message.requestId) && message.requestId! > 0 && message.requestId! <= this.request, 'view request identity');
            if (message.requestId !== this.request || !this.pending) return;
          }
          if (this.snapshot && (message.kind === 'progress' || message.kind === 'complete')) return;
          requireData(message.gameKey === null ? message.kind === 'error' && this.key === null : isKey(message.gameKey) && (!this.key || message.gameKey === this.key), 'game identity changed');
          if (message.gameKey !== null) this.key = message.gameKey;
          if (message.kind === 'progress') {
            requireData(Number.isSafeInteger(message.iterations) && message.iterations >= this.lastIteration && message.iterations <= 10_000_000, 'iteration count');
            this.lastIteration = message.iterations;
            validateRuntime(message.runtime);
            if (message.snapshot !== null) { validateCheckpoint(message.snapshot, game, options); requireData(message.snapshot.gameKey === this.key && message.snapshot.iterations === message.iterations, 'progress identity'); }
          } else if (message.kind === 'complete') {
            validateSnapshot(message.snapshot, game, options, true); validateRuntime(message.runtime);
            requireData(message.snapshot.gameKey === this.key, 'snapshot game');
            validateView(message.view, game, message.snapshot, []);
            this.snapshot = message.snapshot; this.clearTimer();
          } else if (message.kind === 'view') {
            requireData(this.snapshot && this.pending, 'view before completion');
            validateView(message.view, game, this.snapshot, this.pending.path, this.pending.restore);
            if (message.view.state.phase !== 'decision') {
              requireData(message.review && message.review.state.phase === 'decision' && message.review.path.length < message.view.path.length, 'missing preceding decision');
              validateView(message.review, game, this.snapshot, message.view.path.slice(0,message.review.path.length));
            }
            this.pending = null;
          } else {
            requireData(typeof message.message === 'string' && message.message.length > 0, 'error details');
            if (message.requestId === undefined) {
              this.clearTimer(); worker.terminate(); this.worker = null; this.snapshot = null;
            }
            this.pending = null;
          }
          update(message);
        } catch (error) { this.fail(error instanceof Error ? error.message : String(error)); }
      };
      worker.onerror = (event) => { event.preventDefault(); if (this.worker === worker) this.fail(event.message || 'River worker failed'); };
      worker.onmessageerror = () => { if (this.worker === worker) this.fail('River worker returned an unreadable message'); };
      this.timer = setTimeout(() => { this.timer = null; if (this.worker === worker && !this.snapshot) update({ kind: 'overrun', jobId: job }); }, 10_000);
      worker.postMessage({ schemaVersion: 1, kind: 'start', jobId: job, game, options } satisfies RiverRequest);
    } catch (error) { this.fail(String(error)); }
  }
  view(path: string[], restore = false) {
    if (!this.worker || !this.snapshot) throw new Error('No qualified postflop snapshot');
    if (!validPath(path)) throw new Error('Invalid study path');
    this.pending = { path: [...path], restore };
    try { this.worker.postMessage({ schemaVersion: 1, kind: 'view', jobId: this.job, strategyKey: this.snapshot.strategyKey, requestId: ++this.request, path, restore } satisfies RiverRequest); }
    catch (error) { this.fail(String(error)); }
  }
  private clearTimer() { if (this.timer !== null) clearTimeout(this.timer); this.timer = null; }
  private fail(message: string) {
    const notify = this.update; const jobId = this.job; const gameKey = this.key;
    this.clearTimer(); this.worker?.terminate(); this.worker = null; this.snapshot = null; this.pending = null;
    notify?.({ schemaVersion: 1, kind: 'error', jobId, gameKey, message });
  }
  cancel() {
    const active = this.worker !== null;
    this.clearTimer(); this.worker?.terminate(); this.worker = null; this.snapshot = null; this.pending = null;
    if (active) this.update?.({ kind: 'cancelled', jobId: this.job });
    this.update = null;
  }
  dispose() { this.update = null; this.cancel(); }
}
