import type { PostflopGameSpec, RiverOptions, RiverRequest, RiverResponse, RiverSnapshot } from './types';

type Port = Pick<Worker, 'postMessage' | 'terminate' | 'onmessage' | 'onerror' | 'onmessageerror'>;
export type RiverUpdate = RiverResponse | { kind: 'starting' | 'overrun' | 'cancelled'; jobId: number };
let nextJob = 1;

/** Browser lifecycle seam: true cancellation destroys the entire worker/WASM
 * instance, not just a callback. Completed workers retain one immutable policy. */
export class RiverClient {
  private worker: Port | null = null;
  private timer: ReturnType<typeof setTimeout> | null = null;
  private job = 0;
  private key: string | null = null;
  private snapshot: RiverSnapshot | null = null;
  private request = 0;
  private update: ((event: RiverUpdate) => void) | null = null;
  constructor(private factory: () => Port = () => new Worker(new URL('./worker.ts', import.meta.url), { type: 'module' })) {}
  start(game: PostflopGameSpec, options: RiverOptions, update: (event: RiverUpdate) => void) {
    this.cancel(); this.job = nextJob++; this.key = null; this.snapshot = null; this.request = 0; this.update = update;
    const job = this.job;
    update({ kind: 'starting', jobId: job });
    try {
      const worker = this.factory(); this.worker = worker;
      worker.onmessage = (event: MessageEvent<RiverResponse>) => {
        if (this.worker !== worker || event.data?.jobId !== job) return;
        const message = event.data;
        if (message.schemaVersion !== 1 || !['progress', 'complete', 'view', 'error'].includes(message.kind)) { this.fail('Unreadable river worker response'); return; }
        if (message.gameKey !== null) {
          if (!/^[a-f0-9]{64}$/.test(message.gameKey) || this.key && message.gameKey !== this.key) { this.fail('River game identity changed unexpectedly'); return; }
          this.key = message.gameKey;
        }
        if ((message.kind === 'view' || message.kind === 'error' && message.requestId !== undefined) && message.requestId !== this.request) return;
        if (message.kind === 'complete') {
          const quality = message.snapshot?.quality;
          if (!quality?.qualified || !Number.isFinite(quality.nashConvBb) || !Number.isFinite(quality.requestedTargetBb)
            || quality.nashConvBb < 0 || quality.requestedTargetBb <= 0 || quality.nashConvBb > quality.requestedTargetBb
            || !/^[a-f0-9]{64}$/.test(message.snapshot.strategyKey) || message.snapshot.gameKey !== this.key
            || message.view?.gameKey !== this.key || message.view?.strategyKey !== message.snapshot.strategyKey) { this.fail('Unqualified or mismatched river snapshot'); return; }
          this.snapshot = message.snapshot; this.clearTimer();
        }
        if (message.kind === 'view' && (!this.snapshot || message.view?.strategyKey !== this.snapshot.strategyKey || message.view?.gameKey !== this.key)) { this.fail('Stale river strategy view'); return; }
        if (message.kind === 'error' && message.requestId === undefined) {
          this.clearTimer(); worker.terminate(); this.worker = null;
        }
        update(message);
      };
      worker.onerror = (event) => { event.preventDefault(); if (this.worker === worker) this.fail(event.message || 'River worker failed'); };
      worker.onmessageerror = () => { if (this.worker === worker) this.fail('River worker returned an unreadable message'); };
      this.timer = setTimeout(() => { this.timer = null; if (this.worker === worker && !this.snapshot) update({ kind: 'overrun', jobId: job }); }, 10_000);
      worker.postMessage({ schemaVersion: 1, kind: 'start', jobId: job, game, options } satisfies RiverRequest);
    } catch (error) { this.fail(String(error)); }
  }
  view(path: string[]) {
    if (!this.worker || !this.snapshot) throw new Error('No qualified river snapshot');
    this.worker.postMessage({ schemaVersion: 1, kind: 'view', jobId: this.job, strategyKey: this.snapshot.strategyKey, requestId: ++this.request, path } satisfies RiverRequest);
  }
  private clearTimer() { if (this.timer !== null) clearTimeout(this.timer); this.timer = null; }
  private fail(message: string) {
    const notify = this.update; const jobId = this.job; const gameKey = this.key;
    this.clearTimer(); this.worker?.terminate(); this.worker = null; this.snapshot = null;
    notify?.({ schemaVersion: 1, kind: 'error', jobId, gameKey, message });
  }
  cancel() {
    const active = this.worker !== null;
    this.clearTimer(); this.worker?.terminate(); this.worker = null; this.snapshot = null;
    if (active) this.update?.({ kind: 'cancelled', jobId: this.job });
    this.update = null;
  }
  dispose() { this.update = null; this.cancel(); }
}
