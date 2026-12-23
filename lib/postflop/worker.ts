import * as portable from './pkg/postflop_core.js';
import { chooseSolverPlan, decodeSolverPlan } from './backend';
import type { CoreReply, CoreRequest, RiverCheckpoint, RiverRequest, RiverResponse, RiverRuntime, RiverSnapshot, RiverView, SolvePhases } from './types';
import { restoreStudyLine, reviewStudyLine } from './restore';
import { FrozenViews } from './frozen-views';
import { runoutChecks, runoutSchedule, shouldCheckPolicy, useBatchedFlopSchedule, useWideFlopSchedule } from './quality';
import type { PreviewRequest, PreviewReply } from './preview';

// One session per task-owned worker. The client terminates the worker on cancel,
// replacement or unmount, including during synchronous WASM preparation/checks.
let engine: Pick<typeof portable, 'RiverSession' | 'postflop_allocation_stats' | 'postflop_reset_allocation_peak'> = portable;
let session: InstanceType<typeof portable.RiverSession> | null = null;
let computeThreads: 1 | 4 | 8 | 10 = 1;
let largeTree = false;
let wideFlop = false;
let checks: ReturnType<typeof runoutChecks> | null = null;
let nextCheck: number | null = null;
let jobId = 0;
let gameKey: string | null = null;
let strategyKey: string | null = null;
let started = 0;
let memory: WebAssembly.Memory;
let iteration = 0;
let lastProgress = 0;
let lastDecision: RiverView | null = null;
let views: FrozenViews | null = null;
let viewQuota = 0;
const phases: SolvePhases = { assetInitializationMs: 0, preparationMs: 0, trainingMs: 0, qualificationMs: 0, firstViewMs: 0 };
const send = (message: RiverResponse) => self.postMessage(message);
// MessageChannel yields without the nested-timer 4ms clamp, while allowing
// worker messages and true main-thread cancellation between bounded updates.
const channel = new MessageChannel();
channel.port1.onmessage = advance;
function runtime(): RiverRuntime {
  return { elapsedMs: performance.now() - started, computeThreads, allocatorPeakBytes: JSON.parse(engine.postflop_allocation_stats()).peakBytes,
    wasmMemoryBytes: memory.buffer.byteLength, phases: { ...phases } };
}
function advance() {
  try {
    let mark = performance.now(); session!.step(1); iteration++;
    phases.trainingMs += performance.now() - mark;
    // Short early checks, then bounded evaluation intervals. No wall
    // clock deadline discards the solve or silently changes its target.
    const checking = nextCheck === null ? shouldCheckPolicy(iteration, largeTree, wideFlop) : iteration === nextCheck;
    let snapshot: RiverCheckpoint | RiverSnapshot | null = null;
    if (checking) { mark = performance.now(); snapshot = JSON.parse(session!.checkpoint()); phases.qualificationMs += performance.now() - mark; }
    if (snapshot && 'strategyKey' in snapshot && snapshot.quality.qualified) {
      strategyKey = snapshot.strategyKey;
      views = new FrozenViews(gameKey!, strategyKey, (key,path) => session!.view(key,path), viewQuota);
      mark = performance.now(); const view = views.read(strategyKey, []); phases.firstViewMs = performance.now() - mark;
      lastDecision = view;
      send({ schemaVersion: 1, kind: 'complete', jobId, gameKey: gameKey!, snapshot, view, runtime: runtime() });
      return;
    }
    if (snapshot && checks) {
      nextCheck = checks.next(iteration, snapshot.quality);
    }
    if (checking || performance.now() - lastProgress >= 500) {
      send({ schemaVersion: 1, kind: 'progress', jobId, gameKey: gameKey!, iterations: iteration, snapshot, runtime: runtime() });
      lastProgress = performance.now();
    }
    channel.port2.postMessage(null);
  } catch (error) {
    send({ schemaVersion: 1, kind: 'error', jobId, gameKey, message: error instanceof Error ? error.message : String(error) });
    session?.free(); session = null;
  }
}
self.onmessage = async (event: MessageEvent<RiverRequest | PreviewRequest>) => {
  const request = event.data;
  if (request.schemaVersion !== 1) return;
  if (request.kind === 'view') {
    if (request.jobId !== jobId || !session || !strategyKey) return;
    try {
      const read = (path: string[]): RiverView => views!.read(request.strategyKey, path);
      const view = restoreStudyLine(read, request.path, request.restore);
      const review = reviewStudyLine(read, view, lastDecision);
      lastDecision = view.state.phase === 'decision' ? view : review!;
      send({ schemaVersion: 1, kind: 'view', jobId, gameKey: gameKey!, requestId: request.requestId, view, review });
    } catch (error) {
      send({ schemaVersion: 1, kind: 'error', jobId, gameKey, message: error instanceof Error ? error.message : String(error), requestId: request.requestId });
    }
    return;
  }
  if ((request.kind !== 'start' && request.kind !== 'preview') || session || jobId) return;
  jobId = request.jobId; started = performance.now();
  try {
    let mark = performance.now(); const wasm = await portable.default(); memory = wasm.memory;
    phases.assetInitializationMs = performance.now() - mark;
    const encoded = JSON.stringify({ game: request.game, options: request.options });
    mark = performance.now();
    const threadedSupport = self.crossOriginIsolated && typeof SharedArrayBuffer !== 'undefined'
      && WebAssembly.validate(new Uint8Array([0,97,115,109,1,0,0,0,5,4,1,3,1,1]))
      // Only the threaded module uses SIMD. Check i8x16.splat before importing it.
      && WebAssembly.validate(new Uint8Array([0,97,115,109,1,0,0,0,1,5,1,96,0,1,123,3,2,1,0,10,8,1,6,0,65,0,253,15,11]));
    let plan = chooseSolverPlan(lanes => decodeSolverPlan(portable.postflop_solver_plan(encoded, lanes), lanes),
      request.game.board.length, threadedSupport, self.navigator.hardwareConcurrency);
    // Try all-in tables at the original plan's lane count. The extra
    // storage must never displace lanes or exclude a previously legal solve.
    // Preview and start perform exactly the same budget check.
    wideFlop = useWideFlopSchedule(request.game);
    const encode = (trainingSchedule: string) =>
      JSON.stringify({ game: request.game, options: request.options, trainingSchedule });
    let sessionInput = wideFlop ? encode('wide-flop') : encoded;
    const runout = wideFlop && plan.fits ? runoutSchedule(plan.maximumPrivateRows) : null;
    const batch = plan.maximumPrivateRows > 128 ? 'wide-flop-batched-extended' : 'wide-flop-batched';
    const schedules = !runout ? [] : useBatchedFlopSchedule(request.game, plan, request.options.targetPotFraction)
      ? [batch, runout] : [runout];
    for (const schedule of schedules) {
      const candidate = encode(schedule);
      const tables = decodeSolverPlan(portable.postflop_solver_plan(candidate, plan.workerThreads), plan.workerThreads);
      if (tables.gameKey !== plan.gameKey || tables.memoryBudgetBytes !== plan.memoryBudgetBytes) {
        throw new Error('Runout planning changed the game or budget');
      }
      if (tables.fits) {
        sessionInput = candidate;
        plan = tables;
        checks = runoutChecks(plan, request.options.targetPotFraction, schedule === batch);
        nextCheck = checks.first;
        break;
      }
    }
    if (request.kind === 'preview') {
      // No thread pool or policy allocation. A solve always runs its own check.
      const inspect: CoreRequest = { schemaVersion: 1, op: 'inspect', game: request.game };
      const reply: CoreReply = JSON.parse(portable.postflop_request(JSON.stringify(inspect)));
      if (!reply.ok) throw new Error(reply.error.message);
      if (reply.result.gameKey !== plan.gameKey) throw new Error('Preview action list belongs to another game');
      const rootActions = reply.result.actions;
      self.postMessage({ schemaVersion: 1, kind: 'plan', jobId, plan, rootActions } satisfies PreviewReply);
      return;
    }
    largeTree = plan.comboActionCellsUpperBound >= 5_000_000;
    phases.preparationMs += performance.now() - mark;
    if (plan.workerThreads) {
      mark = performance.now();
      const threaded = await import('./pkg-threaded/postflop_core.js');
      const initialized = await threaded.default();
      // The coordinator handles one chunk itself; only the other lanes need
      // nested workers. Cancellation terminates the task-owned worker tree.
      await threaded.initThreadPool(plan.workerThreads - 1);
      engine = threaded; memory = initialized.memory; computeThreads = plan.workerThreads;
      phases.assetInitializationMs += performance.now() - mark;
    }
    engine.postflop_reset_allocation_peak();
    mark = performance.now();
    session = new engine.RiverSession(sessionInput);
    // Keep navigation reuse small; this quota is separate from WASM allocation
    // diagnostics and is released with the task-owned worker on replacement.
    viewQuota = Math.min(8 * 1024 * 1024, Math.floor(request.options.memoryBudgetBytes / 64));
    phases.preparationMs += performance.now() - mark;
    gameKey = session.game_key();
    if (gameKey !== plan.gameKey) throw new Error('Solver backend changed the planned game');
    send({ schemaVersion: 1, kind: 'progress', jobId, gameKey, iterations: 0, snapshot: null, runtime: runtime() });
    channel.port2.postMessage(null);
  } catch (error) {
    send({ schemaVersion: 1, kind: 'error', jobId, gameKey, message: error instanceof Error ? error.message : String(error) });
    session?.free(); session = null;
  }
};
