import type { LiveCommand, LiveFrame } from './live-types';
import { validateLiveFrame } from './live-validation';
import type { FlopInitialization, PostflopGameSpec, RiverOptions, RiverRequest, RiverResponse, RiverSnapshot } from './types';
import { isKey, requireData, validateAdaptiveAudit, validateCheckpoint, validateExpandedAudit, validatePinnedSnapshot, validateRetainedPolicy, validateRiverTrials, validateRuntime, validateSnapshot, validateView, validPath } from './protocol';

type Port = Pick<Worker, 'postMessage' | 'terminate' | 'onmessage' | 'onerror' | 'onmessageerror'>;
export type RiverUpdate = RiverResponse | { kind: 'starting' | 'overrun' | 'cancelled'; jobId: number };
type PendingRequest =
  | { kind: 'view'; path: string[]; restore: boolean }
  | { kind: 'live'; command: LiveCommand }
  | { kind: 'activate'; path: string[]; game: PostflopGameSpec; snapshot: RiverSnapshot }
  | { kind: 'audit'; expandedGameKey: string | null; iterations: number; cancelling: boolean; adaptive: boolean };
const auditCancelled = 'Audit cancelled';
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
  private liveFrame: LiveFrame | null = null;
  private request = 0;
  private pending: PendingRequest | null = null;
  private lastIteration = 0;
  private update: ((event: RiverUpdate) => void) | null = null;
  constructor(private factory: () => Port = createStudyWorker) {}
  start(game: PostflopGameSpec, options: RiverOptions, update: (event: RiverUpdate) => void, initialization?: FlopInitialization) {
    this.cancel(); this.job = nextJob++; this.key = null; this.snapshot = null; this.request = 0; this.pending = null; this.lastIteration = 0; this.update = update;
    const job = this.job;
    let activeGame = game;
    update({ kind: 'starting', jobId: job });
    try {
      const worker = this.factory(); this.worker = worker;
      worker.onmessage = (event: MessageEvent<RiverResponse>) => {
        if (this.worker !== worker) return;
        if (!Number.isSafeInteger(event.data?.jobId) || event.data.jobId <= 0) { this.fail('Unreadable postflop worker response'); return; }
        if (event.data.jobId !== job) return;
        const message = event.data;
        try {
          const audit = message.kind === 'audit' || message.kind === 'audit-progress' || message.kind === 'audit-unverified';
          const activation = message.kind === 'policy-activated' || message.kind === 'policy-unavailable';
          const live = message.kind === 'live' || message.kind === 'live-unavailable';
          requireData(message.schemaVersion === 1 && (audit || activation || live || ['progress', 'complete', 'view', 'error'].includes(message.kind)), 'worker message');
          if (audit || activation || live || message.kind === 'view' || message.kind === 'error' && message.requestId !== undefined) {
            requireData(Number.isSafeInteger(message.requestId) && message.requestId! > 0 && message.requestId! <= this.request, 'request identity');
            if (message.requestId !== this.request || !this.pending) return;
            const expectedKind = audit ? 'audit' : activation ? 'activate' : live ? 'live' : 'view';
            requireData(this.pending.kind === expectedKind, 'request kind changed');
          }
          if (this.snapshot && (message.kind === 'progress' || message.kind === 'complete')) return;
          requireData(message.gameKey === null ? message.kind === 'error' && this.key === null : isKey(message.gameKey) && (!this.key || message.gameKey === this.key), 'game identity changed');
          if (message.gameKey !== null) this.key = message.gameKey;
          if (message.kind === 'progress') {
            requireData(Number.isSafeInteger(message.iterations) && message.iterations >= this.lastIteration && message.iterations <= 10_000_000, 'iteration count');
            this.lastIteration = message.iterations;
            validateRuntime(message.runtime);
            if (message.snapshot !== null) { validateCheckpoint(message.snapshot, activeGame, options); requireData(message.snapshot.gameKey === this.key && message.snapshot.iterations === message.iterations, 'progress identity'); }
          } else if (message.kind === 'complete') {
            validateSnapshot(message.snapshot, activeGame, options, true); validateRuntime(message.runtime);
            requireData(message.snapshot.gameKey === this.key, 'snapshot game');
            validateView(message.view, activeGame, message.snapshot, []);
            this.snapshot = message.snapshot; this.clearTimer();
          } else if (message.kind === 'view') {
            requireData(this.snapshot && this.pending?.kind === 'view', 'view before completion');
            validateView(message.view, activeGame, this.snapshot, this.pending.path, this.pending.restore);
            if (message.view.state.phase !== 'decision') {
              requireData(message.review && message.review.state.phase === 'decision' && message.review.path.length < message.view.path.length, 'missing preceding decision');
              validateView(message.review, activeGame, this.snapshot, message.view.path.slice(0,message.review.path.length));
            }
            this.pending = null;
          } else if (live) {
            const pending = this.pending;
            requireData(pending?.kind === 'live' && this.snapshot && message.strategyKey === this.snapshot.strategyKey, 'live strategy identity');
            if (message.kind === 'live') {
              const previous = pending.command.kind === 'deal' ? null : this.liveFrame;
              validateLiveFrame(message.frame, activeGame, pending.command, previous);
              this.liveFrame = structuredClone(message.frame);
            } else {
              requireData(typeof message.reason === 'string' && message.reason.trim().length > 0, 'live refusal details');
              this.liveFrame = null;
            }
            this.pending = null;
          } else if (activation) {
            const pending = this.pending;
            requireData(pending?.kind === 'activate' && this.snapshot && message.strategyKey === this.snapshot.strategyKey, 'policy activation identity');
            if (message.kind === 'policy-activated') {
              validateSnapshot(message.snapshot, pending.game, options, true);
              validatePinnedSnapshot(message.snapshot, pending.snapshot);
              validateRuntime(message.runtime);
              requireData(message.runtime.allocatorPeakBytes <= options.memoryBudgetBytes, 'retained policy working memory');
              validateView(message.view, pending.game, message.snapshot, pending.path, true);
              if (message.view.state.phase !== 'decision') {
                requireData(message.review && message.review.state.phase === 'decision' && message.review.path.length < message.view.path.length, 'missing preceding decision');
                validateView(message.review, pending.game, message.snapshot, message.view.path.slice(0, message.review.path.length));
              }
              activeGame = pending.game;
              this.key = message.snapshot.gameKey;
              this.snapshot = message.snapshot;
            } else {
              requireData(typeof message.reason === 'string' && message.reason.length > 0, 'policy activation refusal');
            }
            this.pending = null;
          } else if (audit) {
            const pending = this.pending;
            requireData(pending?.kind === 'audit' && this.snapshot && message.strategyKey === this.snapshot.strategyKey, 'audit strategy identity');
            if (message.kind === 'audit-progress') {
              if (pending.cancelling) return;
              requireData(isKey(message.expandedGameKey) && message.expandedGameKey !== message.gameKey &&
                (!pending.expandedGameKey || message.expandedGameKey === pending.expandedGameKey), 'expanded game identity');
              requireData(Number.isSafeInteger(message.iterations) && message.iterations >= pending.iterations && message.iterations <= 10_000_000, 'expanded iteration count');
              if (message.checkpoint !== null) {
                validateCheckpoint(message.checkpoint, activeGame, options);
                requireData(message.checkpoint.gameKey === message.expandedGameKey && message.checkpoint.iterations === message.iterations, 'expanded checkpoint identity');
              }
              pending.expandedGameKey = message.expandedGameKey;
              pending.iterations = message.iterations;
            } else {
              this.pending = null;
              if (message.kind === 'audit' || message.runtime !== undefined) validateRuntime(message.runtime);
              if (pending.cancelling) {
                update({ schemaVersion: 1, kind: 'audit-unverified', jobId: job, gameKey: message.gameKey,
                  strategyKey: message.strategyKey, requestId: message.requestId, reason: auditCancelled, runtime: message.runtime });
                return;
              }
              if (message.kind === 'audit') {
                validateSnapshot(message.expandedSnapshot, activeGame, options, true);
                requireData(Number.isSafeInteger(message.combinedEstimatedPeakBytes) &&
                  message.combinedEstimatedPeakBytes >= message.expandedSnapshot.estimatedPeakBytes &&
                  message.combinedEstimatedPeakBytes <= options.memoryBudgetBytes &&
                  message.runtime.allocatorPeakBytes <= options.memoryBudgetBytes, 'expanded audit working memory');
                requireData(message.expandedSnapshot.iterations >= pending.iterations &&
                  (!pending.expandedGameKey || message.expandedSnapshot.gameKey === pending.expandedGameKey), 'expanded snapshot identity');
                validateAdaptiveAudit(message.adaptive, activeGame, this.snapshot, message.expandedSnapshot, pending.adaptive);
                validateExpandedAudit(message.audit, activeGame, this.snapshot, message.expandedSnapshot, false, pending.adaptive);
                validateRiverTrials(message.riverTrials, activeGame, options, this.snapshot, message.expandedSnapshot, message.audit);
                validateRetainedPolicy(message.retainedPolicy, activeGame, options, this.snapshot, message.expandedSnapshot, message.audit, pending.adaptive);
              } else {
                requireData(typeof message.reason === 'string' && message.reason.length > 0, 'audit refusal details');
              }
            }
          } else {
            requireData(typeof message.message === 'string' && message.message.length > 0, 'error details');
            if (message.requestId === undefined) {
              this.clearTimer(); worker.terminate(); this.worker = null; this.snapshot = null; this.liveFrame = null;
            }
            this.pending = null;
          }
          update(message);
        } catch (error) { this.fail(error instanceof Error ? error.message : String(error)); }
      };
      worker.onerror = (event) => { event.preventDefault(); if (this.worker === worker) this.fail(event.message || 'River worker failed'); };
      worker.onmessageerror = () => { if (this.worker === worker) this.fail('River worker returned an unreadable message'); };
      this.timer = setTimeout(() => { this.timer = null; if (this.worker === worker && !this.snapshot) update({ kind: 'overrun', jobId: job }); }, 10_000);
      worker.postMessage({ schemaVersion: 1, kind: 'start', jobId: job, game, options, ...(initialization && { initialization }) } satisfies RiverRequest);
    } catch (error) { this.fail(String(error)); }
  }
  view(path: string[], restore = false) {
    if (!this.worker || !this.snapshot) throw new Error('No qualified postflop snapshot');
    if (this.pending?.kind === 'audit') throw new Error('The expanded-tree audit is running');
    if (this.pending?.kind === 'activate') throw new Error('A retained policy is being activated');
    if (this.pending?.kind === 'live') throw new Error('A live postflop request is already running');
    if (!validPath(path)) throw new Error('Invalid study path');
    this.liveFrame = null;
    this.pending = { kind: 'view', path: [...path], restore };
    try { this.worker.postMessage({ schemaVersion: 1, kind: 'view', jobId: this.job, strategyKey: this.snapshot.strategyKey, requestId: ++this.request, path, restore } satisfies RiverRequest); }
    catch (error) { this.fail(String(error)); }
  }
  live(command: LiveCommand) {
    if (!this.worker || !this.snapshot) throw new Error('No qualified postflop snapshot');
    if (this.pending) throw new Error('A postflop request is already running');
    if (!validPath(command.path)) throw new Error('Invalid live postflop path');
    const requested = { ...command, path: [...command.path] };
    this.pending = { kind: 'live', command: requested };
    try {
      this.worker.postMessage({ schemaVersion: 1, kind: 'live', jobId: this.job, gameKey: this.snapshot.gameKey,
        strategyKey: this.snapshot.strategyKey, requestId: ++this.request, command: requested } satisfies RiverRequest);
    } catch (error) { this.fail(String(error)); }
  }
  endLive() {
    this.liveFrame = null;
    if (!this.worker || !this.snapshot || this.pending && this.pending.kind !== 'live') return;
    this.pending = null;
    try {
      this.worker.postMessage({ schemaVersion: 1, kind: 'end-live', jobId: this.job, gameKey: this.snapshot.gameKey,
        strategyKey: this.snapshot.strategyKey, requestId: ++this.request } satisfies RiverRequest);
    } catch (error) { this.fail(String(error)); }
  }
  activatePolicy(game: PostflopGameSpec, snapshot: RiverSnapshot, path: string[]) {
    if (!this.worker || !this.snapshot) throw new Error('No qualified postflop snapshot');
    if (this.pending) throw new Error('A postflop request is already running');
    if (!validPath(path)) throw new Error('Invalid retained study path');
    this.liveFrame = null;
    this.pending = { kind: 'activate', path: [...path], game, snapshot };
    try {
      this.worker.postMessage({ schemaVersion: 1, kind: 'activate-policy', jobId: this.job,
        gameKey: this.snapshot.gameKey, strategyKey: this.snapshot.strategyKey, requestId: ++this.request,
        targetGameKey: snapshot.gameKey, targetStrategyKey: snapshot.strategyKey, path } satisfies RiverRequest);
    } catch (error) { this.fail(String(error)); }
  }
  audit(adaptive = false) {
    if (!this.worker || !this.snapshot) throw new Error('No qualified postflop snapshot');
    if (this.pending) throw new Error('A postflop request is already running');
    this.liveFrame = null;
    this.pending = { kind: 'audit', expandedGameKey: null, iterations: 0, cancelling: false, adaptive };
    this.request++;
    this.sendAudit('audit', this.worker, this.snapshot, adaptive);
  }
  cancelAudit() {
    if (!this.worker || !this.snapshot || this.pending?.kind !== 'audit' || this.pending.cancelling) return false;
    this.pending.cancelling = true;
    this.sendAudit('cancel-audit', this.worker, this.snapshot);
    return true;
  }
  private sendAudit(kind: 'audit' | 'cancel-audit', worker: Port, snapshot: RiverSnapshot, adaptive = false) {
    try {
      worker.postMessage({ schemaVersion: 1, kind, jobId: this.job, gameKey: snapshot.gameKey,
        strategyKey: snapshot.strategyKey, requestId: this.request, ...(adaptive ? { adaptive: true } : {}) } satisfies RiverRequest);
    } catch (error) { this.fail(String(error)); }
  }
  private clearTimer() { if (this.timer !== null) clearTimeout(this.timer); this.timer = null; }
  private fail(message: string) {
    const notify = this.update; const jobId = this.job; const gameKey = this.key;
    this.clearTimer(); this.worker?.terminate(); this.worker = null; this.snapshot = null; this.liveFrame = null; this.pending = null;
    notify?.({ schemaVersion: 1, kind: 'error', jobId, gameKey, message });
  }
  cancel() {
    const active = this.worker !== null;
    this.clearTimer(); this.worker?.terminate(); this.worker = null; this.snapshot = null; this.liveFrame = null; this.pending = null;
    if (active) this.update?.({ kind: 'cancelled', jobId: this.job });
    this.update = null;
  }
  dispose() { this.update = null; this.cancel(); }
}
