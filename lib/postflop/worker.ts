import * as portable from './pkg/postflop_core.js';
import { chooseWorkerPlan, decodeSolverPlan } from './backend';
import type { SolverPlan } from './backend';
import { buildAdaptiveGame, buildExpandedGame, expansionShortlist, jointRiverShortlist, referenceExpansionFits } from './expansion';
import type { ExpansionOpportunity, ExpansionSize } from './expansion';
import { validPath, validateAdaptiveAudit, validateCheckpoint, validateExpandedAudit, validateRetainedPolicy, validateRiverTrials, validateSnapshot, validateView } from './protocol';
import type { AdaptiveAudit, CoreReply, CoreRequest, ExpandedAudit, PostflopGameSpec, RetainedPolicy, RiverCheckpoint, RiverOptions, RiverRequest, RiverResponse, RiverRuntime, RiverSnapshot, RiverTrial, RiverView, SolvePhases, TrainingSchedule } from './types';
import { restoreStudyLine, reviewStudyLine } from './restore';
import { FrozenViews } from './frozen-views';
import { LivePlay } from './live-play';
import { compactTrainingSchedules, runoutChecks, runoutSchedule, shouldCheckPolicy, useCompactFlopSchedule, useSeededFlopSchedule, useWideFlopSchedule } from './quality';
import type { PreviewRequest, PreviewReply } from './preview';

// Each worker retains one study. The audit reference and any river trial use
// the same WASM module so Rust can compare their frozen policies directly.
// Cancelling the entire study terminates the worker and interrupts WASM.
let engine: Pick<typeof portable, 'RiverSession' | 'postflop_allocation_stats' | 'postflop_reset_allocation_peak'> = portable;
let session: InstanceType<typeof portable.RiverSession> | null = null;
let baseGame: PostflopGameSpec | null = null;
let baseOptions: RiverOptions | null = null;
let basePlan: SolverPlan | null = null;
let baseSnapshot: RiverSnapshot | null = null;
let baseRuntime: RiverRuntime | null = null;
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
let live: LivePlay | null = null;
let views: FrozenViews | null = null;
let viewQuota = 0;
type AuditIdentity = Omit<Extract<RiverRequest, { kind: 'audit' | 'cancel-audit' }>, 'kind' | 'adaptive'>;
const RIVER_TRIAL_MAX_CELLS = 250_000;
const RIVER_TRIAL_MAX_ITERATIONS = 512;
const RIVER_TRIAL_BATCH = 8;
const RIVER_REFINEMENT_TARGET = 0.005;
interface ResidentPolicy {
  session: InstanceType<typeof portable.RiverSession>;
  game: PostflopGameSpec;
  plan: SolverPlan;
  snapshot: RiverSnapshot;
  runtime: RiverRuntime;
  offeredBy?: AuditIdentity;
}
let alternatePolicy: ResidentPolicy | null = null;
type PendingPromotion = Omit<ResidentPolicy, 'runtime' | 'snapshot' | 'offeredBy'> & { offer: RetainedPolicy };
interface PendingRiverTrial {
  additions: ExpansionSize[];
  game: PostflopGameSpec;
  plan: SolverPlan;
  session: InstanceType<typeof portable.RiverSession>;
  snapshot?: RiverSnapshot;
  iterations: number;
}
interface RiverScreening {
  shortlist: ExpansionOpportunity[];
  jointShortlist?: ExpansionSize[][];
  baseline: ExpandedAudit;
  trials: RiverTrial[];
  trial?: PendingRiverTrial;
}
interface PendingAudit {
  adaptive?: AdaptiveAudit;
  identity: AuditIdentity;
  expanded: InstanceType<typeof portable.RiverSession>;
  game: PostflopGameSpec;
  additions: ExpansionSize[];
  plan: SolverPlan;
  combinedEstimatedPeakBytes: number;
  schedule?: TrainingSchedule;
  checks: ReturnType<typeof runoutChecks> | null;
  nextCheck: number | null;
  expandedSnapshot?: RiverSnapshot;
  riverScreening?: RiverScreening;
  iterations: number;
  started: number;
  phases: NonNullable<RiverRuntime['auditPhases']>;
  lastProgress: number;
}
let pendingAudit: PendingAudit | null = null;
const phases: SolvePhases = { assetInitializationMs: 0, preparationMs: 0, trainingMs: 0, qualificationMs: 0, firstViewMs: 0 };
const send = (message: RiverResponse) => self.postMessage(message);
// MessageChannel yields without the nested-timer 4ms clamp, while allowing
// worker messages and true main-thread cancellation between bounded updates.
const channel = new MessageChannel();
channel.port1.onmessage = advance;
const auditChannel = new MessageChannel();
auditChannel.port1.onmessage = (event: MessageEvent<number>) => advanceAudit(event.data);
function runtime(since: number): RiverRuntime {
  return { elapsedMs: performance.now() - since, computeThreads, allocatorPeakBytes: JSON.parse(engine.postflop_allocation_stats()).peakBytes,
    wasmMemoryBytes: memory.buffer.byteLength };
}
function studyRuntime(): RiverRuntime {
  return { ...runtime(started), phases: { ...phases } };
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
      // A Standard seeded flop may retain signed f32 regrets as an optional
      // expansion seed. The live allocation counts against audit preflight.
      if (baseGame!.board.length === 3 && baseOptions!.targetPotFraction === 0.005) session!.freeze_for_expansion();
      else session!.finish_training();
      baseSnapshot = snapshot;
      strategyKey = snapshot.strategyKey;
      views = new FrozenViews(gameKey!, strategyKey, (key,path) => session!.view(key,path), viewQuota);
      mark = performance.now(); const view = views.read(strategyKey, []); phases.firstViewMs = performance.now() - mark;
      lastDecision = view;
      baseRuntime = studyRuntime();
      send({ schemaVersion: 1, kind: 'complete', jobId, gameKey: gameKey!, snapshot, view, runtime: baseRuntime });
      return;
    }
    if (snapshot && checks) {
      nextCheck = checks.next(iteration, snapshot.quality);
    }
    if (checking || performance.now() - lastProgress >= 500) {
      send({ schemaVersion: 1, kind: 'progress', jobId, gameKey: gameKey!, iterations: iteration, snapshot, runtime: studyRuntime() });
      lastProgress = performance.now();
    }
    channel.port2.postMessage(null);
  } catch (error) {
    send({ schemaVersion: 1, kind: 'error', jobId, gameKey, message: error instanceof Error ? error.message : String(error) });
    session?.free(); session = null;
  }
}

function planAudit(game: PostflopGameSpec, options: RiverOptions, retainedBytes: number) {
  // Both WASM objects must belong to this initialized module and pool. Choose
  // training from the expanded game's own eligibility at that lane count.
  const lanes = computeThreads === 1 ? 0 : computeThreads;
  const preflight = (schedule?: TrainingSchedule) => {
    const encoded = JSON.stringify({ game, options, trainingSchedule: schedule });
    return { encoded, plan: decodeSolverPlan(portable.postflop_solver_plan(encoded, lanes), lanes) };
  };
  const classic = preflight();
  const schedules: Array<TrainingSchedule | undefined> = [];
  if (lanes && useCompactFlopSchedule(game, classic.plan, options.targetPotFraction)) {
    schedules.push(...compactTrainingSchedules(game));
  }
  if (useWideFlopSchedule(game)) {
    if (useSeededFlopSchedule(game, classic.plan, options.targetPotFraction)) schedules.push('wide-flop-seeded');
    const runout = runoutSchedule(classic.plan.maximumPrivateRows);
    if (runout) schedules.push(runout);
    schedules.push('wide-flop');
  } else {
    schedules.push(undefined);
  }
  let lowestProjection = Infinity;
  for (const schedule of schedules) {
    const { encoded, plan } = schedule === undefined ? classic : preflight(schedule);
    if (plan.gameKey !== classic.plan.gameKey || plan.memoryBudgetBytes !== options.memoryBudgetBytes) {
      throw new Error('Expanded preflight changed the game or requested budget');
    }
    const combinedEstimatedPeakBytes = retainedBytes + plan.estimatedPeakBytes;
    if (combinedEstimatedPeakBytes <= options.memoryBudgetBytes) {
      return { encoded, plan, schedule, combinedEstimatedPeakBytes };
    }
    lowestProjection = Math.min(lowestProjection, combinedEstimatedPeakBytes);
  }
  throw new Error(`memory-budget: projected ${lowestProjection} bytes for both games exceeds explicit budget ${options.memoryBudgetBytes}`);
}

function sendAuditProgress(audit: PendingAudit, checkpoint: RiverCheckpoint | null) {
  send({ ...audit.identity, kind: 'audit-progress', expandedGameKey: audit.plan.gameKey, iterations: audit.iterations, checkpoint });
  audit.lastProgress = performance.now();
}

function releaseAudit(keep?: InstanceType<typeof portable.RiverSession>) {
  const active = pendingAudit;
  pendingAudit = null;
  try {
    if (active?.riverScreening) releaseRiverTrial(active.riverScreening, keep);
  } finally {
    if (active?.expanded !== keep) active?.expanded.free();
  }
}

function failAudit(identity: AuditIdentity, error: unknown) {
  let reason = (error instanceof Error ? error.message : String(error)) || 'Expanded audit failed';
  try {
    releaseAudit();
  } catch {
    reason += '. Expanded session cleanup failed.';
  }
  send({ ...identity, kind: 'audit-unverified', reason, runtime: runtime(started) });
}

function releaseAlternatePolicy() {
  const alternate = alternatePolicy;
  alternatePolicy = null;
  alternate?.session.free();
}

function planResidentAudit(game: PostflopGameSpec, adaptive: boolean) {
  const plan = () => planAudit(game, baseOptions!, auditRetainedBytes(basePlan!.estimatedPeakBytes));
  if (!session!.has_warm_regrets()) return plan();
  if (adaptive) {
    try {
      const candidate = plan();
      if (candidate.schedule === 'wide-flop-seeded') return candidate;
    } catch (error) {
      if (!(error instanceof Error && error.message.startsWith('memory-budget:'))) throw error;
    }
  }
  // The optional seed must never displace a solve that otherwise fits.
  session!.release_warm_regrets();
  return plan();
}

function startAudit(identity: AuditIdentity, adaptive: boolean) {
  const auditStarted = performance.now();
  try {
    releaseAlternatePolicy();
    if (adaptive && (baseGame!.board.length !== 3 || baseOptions!.targetPotFraction !== 0.005)) {
      throw new Error('Adaptive sizing requires a qualified Standard flop');
    }
    const selection = adaptive ? buildAdaptiveGame(baseGame!) : undefined;
    const { game, actions, additions } = selection ?? buildExpandedGame(baseGame!);
    if (actions.length === 0) throw new Error('No additional legal wagers in the audit menu');
    const { encoded, plan, schedule, combinedEstimatedPeakBytes } = planResidentAudit(game, adaptive);
    const warmStart = adaptive && schedule === 'wide-flop-seeded' && session!.has_warm_regrets();
    if (plan.gameKey === identity.gameKey) throw new Error('Expanded audit did not add any wagers');
    const checks = schedule && schedule !== 'wide-flop' ? runoutChecks(plan, baseOptions!.targetPotFraction, schedule, game) : null;
    engine.postflop_reset_allocation_peak();
    const expanded = new engine.RiverSession(encoded);
    const phases = { preparationMs: performance.now() - auditStarted, trainingMs: 0, qualificationMs: 0, comparisonMs: 0 };
    const first = warmStart ? (plan.maximumPrivateRows < 128 ? 112 : 68) : checks?.first;
    pendingAudit = { identity, expanded, game, additions, plan, schedule, checks, combinedEstimatedPeakBytes, phases,
      adaptive: selection && { screenedCandidates: selection.screenedCandidates, legalCandidates: selection.legalCandidates, warmStart },
      nextCheck: first ?? null, iterations: 0, started: auditStarted, lastProgress: auditStarted };
    if (warmStart) {
      expanded.warm_start_from(session!, 0.18);
      phases.preparationMs = performance.now() - auditStarted;
    }
    if (expanded.game_key() !== plan.gameKey) throw new Error('Solver backend changed the planned expanded game');
    sendAuditProgress(pendingAudit, null);
    auditChannel.port2.postMessage(identity.requestId);
  } catch (error) {
    failAudit(identity, error);
  }
}

function auditRetainedBytes(fallbackBytes: number) {
  const stats = JSON.parse(engine.postflop_allocation_stats());
  const liveBytes: number = stats.enabled ? stats.liveBytes : fallbackBytes;
  const scratchBytes = session!.audit_scratch_bytes();
  if (!Number.isSafeInteger(liveBytes) || liveBytes < 0 || !Number.isSafeInteger(scratchBytes) || scratchBytes <= 0) {
    throw new Error('Cannot measure the memory required by the expanded audit');
  }
  return liveBytes + viewQuota + scratchBytes;
}

function releaseRiverTrial(screening: RiverScreening, keep?: InstanceType<typeof portable.RiverSession>) {
  const trial = screening.trial;
  screening.trial = undefined;
  if (trial?.session !== keep) trial?.session.free();
}

function startRiverTrial(active: PendingAudit, screening: RiverScreening, additions: ExpansionSize[]) {
  const revised = buildExpandedGame(baseGame!, additions);
  if (revised.additions.length !== additions.length) return;
  const { game } = revised;
  const retainedBytes = auditRetainedBytes(basePlan!.estimatedPeakBytes + active.plan.estimatedPeakBytes);
  const { encoded, plan, combinedEstimatedPeakBytes } = planAudit(game, baseOptions!, retainedBytes);
  if (plan.comboActionCellsUpperBound > RIVER_TRIAL_MAX_CELLS || plan.gameKey === active.identity.gameKey) return;
  const trialSession = new engine.RiverSession(encoded);
  screening.trial = { additions, game, plan, session: trialSession, iterations: 0 };
  if (trialSession.game_key() !== plan.gameKey) throw new Error('Solver backend changed the planned river trial');
  active.combinedEstimatedPeakBytes = Math.max(active.combinedEstimatedPeakBytes, combinedEstimatedPeakBytes);
}

function nextRiverTrial(screening: RiverScreening, targetBb: number): ExpansionSize[] | undefined {
  const single = screening.shortlist.shift();
  if (single) {
    const { actor, kind, basisPoints } = single;
    return [{ actor, kind, basisPoints }];
  }
  if (screening.baseline.expandedNashConvBb <= targetBb ||
    screening.trials.some(trial => trial.audit.expandedNashConvBb <= targetBb)) return undefined;
  if (!screening.jointShortlist) {
    // If menu validation fails, do not retry the same shortlist next tick.
    screening.jointShortlist = [];
    screening.jointShortlist = jointRiverShortlist(baseGame!, screening.baseline.candidates);
  }
  return screening.jointShortlist.shift();
}

function advanceRiverScreening(
  active: PendingAudit, screening: RiverScreening, expandedSnapshot: RiverSnapshot,
): 'continue' | 'complete' | PendingPromotion {
  const { requestedTargetBb, startingPotBb } = expandedSnapshot.quality;
  const targetBb = Math.min(requestedTargetBb, startingPotBb * RIVER_REFINEMENT_TARGET);
  try {
    const trial = screening.trial;
    if (!trial) {
      const candidate = nextRiverTrial(screening, targetBb);
      if (!candidate) return 'complete';
      startRiverTrial(active, screening, candidate);
      return 'continue';
    }

    const snapshot = trial.snapshot;
    if (snapshot) {
      const audit: unknown = JSON.parse(trial.session.audit_expanded(active.expanded));
      if (trial.additions.length === 1) {
        const trials = [...screening.trials, { size: trial.additions[0], snapshot, audit }];
        validateRiverTrials(trials, baseGame!, baseOptions!, baseSnapshot!, expandedSnapshot, screening.baseline);
        screening.trials = trials;
        releaseRiverTrial(screening);
      } else {
        validateExpandedAudit(audit, trial.game, snapshot, expandedSnapshot, true);
        if (audit.expandedNashConvBb <= targetBb && audit.expandedNashConvBb < screening.baseline.expandedNashConvBb) {
          const offer = { additions: trial.additions, snapshot, audit };
          validateRetainedPolicy(offer, baseGame!, baseOptions!, baseSnapshot!, expandedSnapshot, screening.baseline);
          return { session: trial.session, game: trial.game, plan: trial.plan, offer };
        }
        // A restricted-game pass can still miss the expanded target. Continue
        // training this game and compare its next qualified checkpoint.
        trial.snapshot = undefined;
        if (trial.iterations === RIVER_TRIAL_MAX_ITERATIONS) releaseRiverTrial(screening);
      }
      return 'continue';
    }

    const end = Math.min(trial.iterations + RIVER_TRIAL_BATCH, RIVER_TRIAL_MAX_ITERATIONS);
    while (trial.iterations < end) {
      trial.session.step(1);
      trial.iterations++;
      if (!shouldCheckPolicy(trial.iterations)) continue;
      const checkpoint: RiverCheckpoint | RiverSnapshot = JSON.parse(trial.session.checkpoint());
      if (checkpoint.gameKey !== trial.plan.gameKey || checkpoint.iterations !== trial.iterations) {
        throw new Error('River trial checkpoint identity changed');
      }
      if ('strategyKey' in checkpoint && checkpoint.quality.qualified) {
        validateSnapshot(checkpoint, trial.game, baseOptions!, true);
        if (checkpoint.estimatedPeakBytes !== trial.plan.estimatedPeakBytes) {
          throw new Error('River trial layout differs from its preflight');
        }
        trial.snapshot = checkpoint;
        return 'continue';
      }
      validateCheckpoint(checkpoint, trial.game, baseOptions!);
    }
    if (trial.iterations === RIVER_TRIAL_MAX_ITERATIONS) releaseRiverTrial(screening);
  } catch {
    // Each trial is optional. Keep the verified baseline and any other trials.
    releaseRiverTrial(screening);
  }
  return 'continue';
}

function finishAudit(
  active: PendingAudit, expandedSnapshot: RiverSnapshot, audit: ExpandedAudit, riverTrials?: RiverTrial[], promotion?: PendingPromotion,
) {
  // River screening also trains independent candidates. Only report this
  // breakdown for the single-reference workflow.
  const auditedRuntime = runtime(active.started);
  if (!active.riverScreening) auditedRuntime.auditPhases = active.phases;
  if (auditedRuntime.allocatorPeakBytes + viewQuota > baseOptions!.memoryBudgetBytes) {
    throw new Error('memory-budget: measured combined allocation exceeded the explicit budget');
  }
  releaseAudit(promotion?.session);
  if (promotion) {
    const { session, game, plan, offer } = promotion;
    alternatePolicy = { session, game, plan, snapshot: offer.snapshot, runtime: auditedRuntime, offeredBy: active.identity };
  }
  send({ ...active.identity, kind: 'audit', expandedSnapshot, audit, riverTrials, ...(active.adaptive && { adaptive: active.adaptive }),
    retainedPolicy: promotion?.offer, combinedEstimatedPeakBytes: active.combinedEstimatedPeakBytes, runtime: auditedRuntime });
}

function advanceAudit(requestId: number) {
  const active = pendingAudit;
  if (!active || active.identity.requestId !== requestId) return;
  try {
    const expandedSnapshot = active.expandedSnapshot;
    if (expandedSnapshot) {
      const screening = active.riverScreening;
      if (screening) {
        const result = advanceRiverScreening(active, screening, expandedSnapshot);
        if (result === 'continue') {
          auditChannel.port2.postMessage(requestId);
        } else {
          finishAudit(active, expandedSnapshot, screening.baseline, screening.trials, result === 'complete' ? undefined : result);
        }
        return;
      }
      const start = performance.now();
      const audit: unknown = JSON.parse(session!.audit_expanded(active.expanded));
      active.phases.comparisonMs = performance.now() - start;
      validateAdaptiveAudit(active.adaptive, baseGame!, baseSnapshot!, expandedSnapshot, !!active.adaptive);
      validateExpandedAudit(audit, baseGame!, baseSnapshot!, expandedSnapshot, false, !!active.adaptive);
      if (baseGame!.board.length === 5 && computeThreads === 1) {
        const shortlist = expansionShortlist(baseGame!, audit.candidates);
        active.riverScreening = { shortlist, baseline: audit, trials: [] };
        auditChannel.port2.postMessage(requestId);
        return;
      }
      const river = baseGame!.board.length === 5;
      const promotion = !river && expandedSnapshot.quality.nashConvBb < audit.expandedNashConvBb &&
        referenceExpansionFits(baseGame!, active.additions, !!active.adaptive)
        ? { session: active.expanded, game: active.game, plan: active.plan, offer: { additions: active.additions, snapshot: expandedSnapshot } }
        : undefined;
      finishAudit(active, expandedSnapshot, audit, river ? [] : undefined, promotion);
      return;
    }
    const start = performance.now();
    active.expanded.step(1);
    const trained = performance.now();
    active.phases.trainingMs += trained - start;
    active.iterations++;
    const checking = active.nextCheck === null
      ? shouldCheckPolicy(active.iterations, active.plan.comboActionCellsUpperBound >= 5_000_000, active.schedule !== undefined)
      : active.iterations === active.nextCheck;
    const checkpoint: RiverCheckpoint | RiverSnapshot | null = checking ? JSON.parse(active.expanded.checkpoint()) : null;
    if (checking) active.phases.qualificationMs += performance.now() - trained;
    if (checkpoint && (checkpoint.gameKey !== active.plan.gameKey || checkpoint.iterations !== active.iterations)) {
      throw new Error('Expanded checkpoint identity changed');
    }
    if (checkpoint && 'strategyKey' in checkpoint && checkpoint.quality.qualified) {
      validateSnapshot(checkpoint, baseGame!, baseOptions!, true);
      if (checkpoint.estimatedPeakBytes !== active.plan.estimatedPeakBytes) {
        throw new Error('Expanded solving layout differs from its preflight');
      }
      // Let cancellation run between qualification and the synchronous comparison.
      active.expanded.finish_training();
      active.expandedSnapshot = checkpoint;
      auditChannel.port2.postMessage(requestId);
      return;
    }
    if (checkpoint) {
      validateCheckpoint(checkpoint, baseGame!, baseOptions!);
      if (active.checks) active.nextCheck = active.checks.next(active.iterations, checkpoint.quality);
    }
    if (checking || performance.now() - active.lastProgress >= 500) sendAuditProgress(active, checkpoint);
    auditChannel.port2.postMessage(requestId);
  } catch (error) {
    failAudit(active.identity, error);
  }
}

function activatePolicy(request: Extract<RiverRequest, { kind: 'activate-policy' }>) {
  const { schemaVersion, jobId, requestId, targetGameKey, targetStrategyKey, path } = request;
  const identity = { schemaVersion, jobId, requestId, gameKey: request.gameKey, strategyKey: request.strategyKey };
  try {
    const alternate = alternatePolicy;
    if (pendingAudit || !alternate || alternate.snapshot.gameKey !== targetGameKey ||
      alternate.snapshot.strategyKey !== targetStrategyKey) {
      throw new Error('The requested verified strategy is unavailable');
    }
    if (!validPath(path)) throw new Error('Invalid retained study path');

    // Restore before swapping ownership. Limit cache use while the previous
    // view cache remains live and recoverable if restoration fails.
    const source = (key: string, encodedPath: string) => alternate.session.view(key, encodedPath);
    const uncached = new FrozenViews(targetGameKey, targetStrategyKey, source, 0);
    const read = (line: string[]) => uncached.read(targetStrategyKey, line);
    const view = restoreStudyLine(read, path, true);
    const review = reviewStudyLine(read, view, null);
    validateView(view, alternate.game, alternate.snapshot, path, true);
    if (review) validateView(review, alternate.game, alternate.snapshot, view.path.slice(0, review.path.length));
    const { allocatorPeakBytes, wasmMemoryBytes } = runtime(started);
    if (allocatorPeakBytes + viewQuota > baseOptions!.memoryBudgetBytes) {
      throw new Error('memory-budget: retained study view exceeded the explicit budget');
    }
    const activatedRuntime = { ...alternate.runtime, allocatorPeakBytes, wasmMemoryBytes };
    const nextViews = new FrozenViews(targetGameKey, targetStrategyKey, source, viewQuota);
    const previous = { session: session!, game: baseGame!, plan: basePlan!, snapshot: baseSnapshot!, runtime: baseRuntime! };
    send({ ...identity, kind: 'policy-activated', snapshot: alternate.snapshot, view, review, runtime: activatedRuntime });
    // Posting can fail while cloning. Commit only after the validated
    // reply is queued, before the worker can service another request.
    alternatePolicy = previous;
    session = alternate.session;
    baseGame = alternate.game;
    basePlan = alternate.plan;
    baseSnapshot = alternate.snapshot;
    baseRuntime = activatedRuntime;
    views = nextViews;
    lastDecision = review ?? view;
    gameKey = targetGameKey;
    strategyKey = targetStrategyKey;
  } catch (error) {
    send({ ...identity, kind: 'policy-unavailable', reason: error instanceof Error ? error.message : String(error) });
  }
}

self.onmessage = async (event: MessageEvent<RiverRequest | PreviewRequest>) => {
  const request = event.data;
  if (request.schemaVersion !== 1) return;
  if (request.kind === 'live' || request.kind === 'end-live') {
    if (!views || !baseSnapshot?.quality.qualified || !baseGame || request.jobId !== jobId ||
        request.gameKey !== gameKey || request.strategyKey !== strategyKey ||
        !Number.isSafeInteger(request.requestId) || request.requestId <= 0) return;
    if (request.kind === 'end-live') { live = null; return; }
    const { schemaVersion, requestId } = request;
    const identity = { schemaVersion, jobId, requestId, gameKey: request.gameKey, strategyKey: request.strategyKey };
    try {
      if (pendingAudit) throw new Error('Finish the audit before playing a hand.');
      if (request.command.kind === 'deal') {
        const frozen = views, snapshot = baseSnapshot, game = baseGame;
        live = new LivePlay(game, path => {
          const view = frozen.read(snapshot.strategyKey, path);
          validateView(view, game, snapshot, path);
          return view;
        }, replay => JSON.parse(portable.postflop_request(JSON.stringify(replay))));
      }
      if (!live) throw new Error('Deal a hand from this strategy before acting.');
      const frame = live.run(request.command);
      if (frame.settlement) live = null;
      send({ ...identity, kind: 'live', frame });
    } catch (error) {
      live = null;
      send({ ...identity, kind: 'live-unavailable', reason: error instanceof Error ? error.message : 'Hand unavailable' });
    }
    return;
  }
  // A hand can never follow the study across a view or strategy switch.
  live = null;
  if (request.kind === 'activate-policy') {
    if (session && strategyKey && request.jobId === jobId && request.gameKey === gameKey && request.strategyKey === strategyKey
      && Number.isSafeInteger(request.requestId) && request.requestId > 0) {
      activatePolicy(request);
    }
    return;
  }
  if (request.kind === 'audit' || request.kind === 'cancel-audit') {
    if (!session || !strategyKey || request.jobId !== jobId || request.gameKey !== gameKey || request.strategyKey !== strategyKey
      || !Number.isSafeInteger(request.requestId) || request.requestId <= 0) return;
    const { kind, adaptive, ...identity } = request;
    if (kind === 'cancel-audit') {
      if (pendingAudit?.identity.requestId === identity.requestId) {
        failAudit(identity, 'Audit cancelled');
      } else if (!pendingAudit) {
        // The final comparison may have posted its result while cancellation
        // was queued. Release only the still-unactivated offer for that audit.
        const offer = alternatePolicy?.offeredBy;
        if (offer?.requestId === identity.requestId && offer.jobId === identity.jobId &&
          offer.gameKey === identity.gameKey && offer.strategyKey === identity.strategyKey) {
          try {
            releaseAlternatePolicy();
          } catch {
            send({ ...identity, kind: 'audit-unverified', reason: 'Audit cancelled. Expanded session cleanup failed.' });
          }
        }
      }
    } else if (!pendingAudit) {
      startAudit(identity, adaptive === true);
    }
    return;
  }
  if (request.kind === 'view') {
    if (request.jobId !== jobId || !session || !strategyKey) return;
    try {
      if (pendingAudit) throw new Error('Cancel the expanded audit before requesting a study view');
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
    mark = performance.now();
    const threadedSupport = self.crossOriginIsolated && typeof SharedArrayBuffer !== 'undefined'
      && WebAssembly.validate(new Uint8Array([0,97,115,109,1,0,0,0,5,4,1,3,1,1]))
      // Only the threaded module uses SIMD. Check i8x16.splat before importing it.
      && WebAssembly.validate(new Uint8Array([0,97,115,109,1,0,0,0,1,5,1,96,0,1,123,3,2,1,0,10,8,1,6,0,65,0,253,15,11]));
    const encode = (trainingSchedule?: TrainingSchedule) =>
      JSON.stringify({ game: request.game, options: request.options, trainingSchedule });
    const { plan, schedule } = chooseWorkerPlan(
      (lanes, schedule) => decodeSolverPlan(portable.postflop_solver_plan(encode(schedule), lanes), lanes),
      request.game, request.options, threadedSupport, self.navigator.hardwareConcurrency, request.initialization,
    );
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
    if (!plan.fits) {
      throw new Error(`memory-budget: projected ${plan.estimatedPeakBytes} bytes exceeds explicit budget ${plan.memoryBudgetBytes}; no actions or hands were removed`);
    }
    largeTree = plan.comboActionCellsUpperBound >= 5_000_000;
    wideFlop = schedule !== undefined;
    if (schedule && schedule !== 'wide-flop') {
      checks = runoutChecks(plan, request.options.targetPotFraction, schedule, request.game);
      nextCheck = checks.first;
    }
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
    session = new engine.RiverSession(encode(schedule));
    baseGame = request.game;
    baseOptions = request.options;
    basePlan = plan;
    // Keep navigation reuse small; this quota is separate from WASM allocation
    // diagnostics and is released with the task-owned worker on replacement.
    viewQuota = Math.min(8 * 1024 * 1024, Math.floor(request.options.memoryBudgetBytes / 64));
    phases.preparationMs += performance.now() - mark;
    gameKey = session.game_key();
    if (gameKey !== plan.gameKey) throw new Error('Solver backend changed the planned game');
    send({ schemaVersion: 1, kind: 'progress', jobId, gameKey, iterations: 0, snapshot: null, runtime: studyRuntime() });
    channel.port2.postMessage(null);
  } catch (error) {
    send({ schemaVersion: 1, kind: 'error', jobId, gameKey, message: error instanceof Error ? error.message : String(error) });
    session?.free(); session = null;
  }
};
