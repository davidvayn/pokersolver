import { RiverClient, type RiverUpdate } from './client';
import { applyExpansionBatch, buildAdaptiveGame, buildExpandedGame, selectExpansion, type ExpansionOpportunity, type ExpansionRecommendation, type ExpansionSize } from './expansion';
import { RIVER_MENU_REASON, type BettingMenu } from './menus';
import { addStudySize, configuredStudyGame, initialRiverDraft, streetCards, streetName, StudyInputError, type RiverDraft, type StudyStreet } from './study';
import type { AdaptiveAudit, ExpandedAudit, FlopInitialization, PostflopGameSpec, RetainedPolicy, RiverOptions, RiverRuntime, RiverSnapshot, RiverTrial, RiverView } from './types';
import type { LiveFrame, LiveCommand, LiveSeat } from './live-types';
import { DEFAULT_STUDY_TARGET } from './quality';
import { hasLegacyDeepSampling, type DeepSetupResult } from './deep-setup-model';

type Transport = Pick<RiverClient, 'start' | 'live' | 'endLive' | 'view' | 'audit' | 'cancelAudit' | 'activatePolicy' | 'cancel' | 'dispose'>;
export interface StudyState {
  deep?: Pick<DeepSetupResult, 'metadata' | 'hero'> & { preferredSeat?: LiveSeat; initialization?: FlopInitialization; editedBetting?: boolean };
  live: LiveFrame | null; livePending: boolean; liveError: string | null;
  draft: RiverDraft; street: StudyStreet; menu: BettingMenu; menuNotice: string; options: RiverOptions;
  phase: 'idle' | 'dirty' | 'solving' | 'restoring' | 'ready' | 'navigating' | 'auditing' | 'activating' | 'cancelled' | 'error';
  snapshot: RiverSnapshot | null; view: RiverView | null; display: RiverView | null;
  path: string[]; unapplied: string[]; runtime: RiverRuntime | null; iterations: number; overrun: boolean;
  appliedExpansions: ExpansionSize[];
  expansionBatchSizes: number[]; adaptiveExpansionBatch: number | null; lastExpansionCount: number; canReuseUndo: boolean;
  audit: ExpandedAudit | null; previousAudit: ExpandedAudit | null; auditAdditions: ExpansionSize[];
  adaptiveAudit: AdaptiveAudit | null;
  referenceOffer: RetainedPolicy | null; reusedOffer: boolean; reusedPolicyRuntime: boolean;
  auditUnverified: string | null; auditCancelling: boolean;
  riverTrials: RiverTrial[]; replayedTrial: boolean;
  recommendation: ExpansionSize | null; recommendationOpportunity: ExpansionOpportunity | null; recommendationReason: ExpansionRecommendation['reason'];
  status: string; notice: string; error: { message: string; field?: keyof RiverDraft | 'customSize'; scope: 'input' | 'solve' | 'line' | 'size' } | null;
}
const clearedLive = { live: null, livePending: false, liveError: null };
const clearedAudit = {
  audit: null, previousAudit: null, auditAdditions: [] as ExpansionSize[], adaptiveAudit: null, auditUnverified: null,
  referenceOffer: null, reusedOffer: false,
  riverTrials: [] as RiverTrial[], replayedTrial: false,
  auditCancelling: false, recommendation: null, recommendationOpportunity: null, recommendationReason: null,
};
export const EXPANDED_STUDY_BUDGET = 4_000_000_000;
export function deepStudyBudget(metadata: DeepSetupResult['metadata']): number {
  return metadata.expanded && metadata.line === 'single' ? EXPANDED_STUDY_BUDGET : 2 * 1024 ** 3;
}

/** A custom edit or further audited expansion has its own game identity. */
export function usesExpandedChartTree(state: StudyState): boolean {
  return state.deep?.metadata.expanded === true && !state.deep.editedBetting &&
    state.menu === 'original' && state.appliedExpansions.length === 0;
}

export function studyFlopInitialization(state: StudyState): FlopInitialization | undefined {
  return usesExpandedChartTree(state) ? state.deep?.initialization : undefined;
}

export const studyBusy = (s: StudyState) => s.livePending || s.live !== null || s.phase === 'solving' || s.phase === 'restoring' || s.phase === 'navigating' || s.phase === 'auditing' || s.phase === 'activating';
export const studySolvePending = (s: StudyState) => s.phase === 'solving'
  || s.phase === 'restoring' && s.runtime !== null && s.runtime.clientElapsedMs === undefined;

type SavedPolicy = { game: PostflopGameSpec; snapshot: RiverSnapshot; state: StudyState };

function referenceComparison({ gameKey, strategyKey, quality }: RiverSnapshot): ExpandedAudit {
  return {
    baseGameKey: gameKey, baseStrategyKey: strategyKey, expandedGameKey: gameKey, expandedStrategyKey: strategyKey,
    startingPotBb: quality.startingPotBb, profileValueBb: quality.profileValueBb,
    restrictedBestResponseValueBb: quality.bestResponseValueBb, expandedBestResponseValueBb: quality.bestResponseValueBb,
    restrictedNashConvBb: quality.nashConvBb, expandedNashConvBb: quality.nashConvBb,
    expandedExploitabilityBb: quality.exploitabilityBb, responseGainBb: quality.responseGainBb,
    addedResponseGainBb: [0, 0], candidates: [],
  };
}

/** Owns one editable study and one worker. UI and tests use the same interface;
 * no model/manifest, storage, React or private hand is needed. */
export class PostflopStudy {
  private state: StudyState = {
    draft: structuredClone(initialRiverDraft), street: 'river', menu: 'original', menuNotice: '', options: { targetPotFraction: DEFAULT_STUDY_TARGET, memoryBudgetBytes: 536870912 },
    phase: 'idle', snapshot: null, view: null, display: null, path: [], unapplied: [], runtime: null, iterations: 0, overrun: false,
    appliedExpansions: [], expansionBatchSizes: [], adaptiveExpansionBatch: null, lastExpansionCount: 0, canReuseUndo: false, reusedPolicyRuntime: false, ...clearedLive, ...clearedAudit,
    status: 'Configure a postflop game, then solve', notice: '', error: null,
  };
  private listeners = new Set<() => void>();
  private revision = 0;
  private desired: string[] = [];
  private restoring = false;
  private comparisonAudit: ExpandedAudit | null = null;
  private activeGame: PostflopGameSpec | null = null;
  // A retained alternate strategy shares the base worker's growing WASM memory.
  private wasmWatermark = 0;
  private pendingActivation: { next: SavedPolicy; undo: SavedPolicy | null } | null = null;
  private cachedUndo: SavedPolicy | null = null;
  private started = 0;
  private restoreWarning: ReturnType<typeof setTimeout> | null = null;
  constructor(private transport: Transport = new RiverClient(), private now: () => number = () => performance.now()) {}
  getSnapshot = () => this.state;
  /** Replays need the actual solved tree, including activated audit sizes.
   * A previously rendered decision cannot start a new job after a state change. */
  decisionSource(state: StudyState) {
    const { snapshot, runtime, options } = state;
    if (state !== this.state || state.phase !== 'ready' || !snapshot?.quality.qualified ||
        !runtime || !this.activeGame) return undefined;
    const viewQuota = Math.min(8 * 1024 * 1024, Math.floor(options.memoryBudgetBytes / 64));
    return {
      game: this.activeGame, snapshot, options, computeThreads: runtime.computeThreads,
      retainedMemoryBytes: this.wasmWatermark + viewQuota,
    };
  }
  /** A chart import starts a new hand, unlike editing the menu of a played line. */
  loadDeepSpot({ draft, game, metadata, hero }: DeepSetupResult, preferredSeat?: LiveSeat, initialization?: FlopInitialization) {
    if (studyBusy(this.state) || hasLegacyDeepSampling(metadata) || 'retainedWeightFraction' in metadata ||
        game.ranges.some((range, seat) => !range.length || range.length !== metadata.availableCombos[seat] ||
          range.length !== metadata.usedCombos[seat])) return false;
    const { options } = this.state;
    this.edit(draft, 'flop', {
      targetPotFraction: Math.min(options.targetPotFraction, DEFAULT_STUDY_TARGET),
      memoryBudgetBytes: deepStudyBudget(metadata),
    }, 'original');
    this.set({ deep: { metadata, hero, preferredSeat, initialization: metadata.expanded ? initialization : undefined }, path: [], unapplied: [], notice: '' });
    return true;
  }
  subscribe = (listener: () => void) => { this.listeners.add(listener); return () => { this.listeners.delete(listener); }; };
  private set(patch: Partial<StudyState>) { this.state = { ...this.state, ...patch }; this.listeners.forEach(l => l()); }
  private clearRestoreWarning() {
    if (this.restoreWarning !== null) clearTimeout(this.restoreWarning);
    this.restoreWarning = null;
  }
  private stop() {
    this.revision++;
    this.clearRestoreWarning();
    this.activeGame = null;
    this.wasmWatermark = 0;
    this.pendingActivation = null;
    this.cachedUndo = null;
    this.transport.cancel();
  }
  edit(patch: Partial<RiverDraft>, street = this.state.street, options: Partial<RiverOptions> = {}, menu = this.state.menu) {
    const draft = Object.keys(patch).length > 0 ? { ...this.state.draft, ...patch } : this.state.draft;
    let menuNotice = this.state.menuNotice;
    if (street === 'river' && menu !== 'original') {
      menu = 'original';
      menuNotice = RIVER_MENU_REASON;
    } else if (menu !== 'original') {
      try {
        menuNotice = configuredStudyGame(draft, street, menu).reason ?? '';
        if (menuNotice) menu = 'original';
      } catch (error) {
        if (!(error instanceof StudyInputError)) throw error;
      }
    } else if (draft !== this.state.draft || menu !== this.state.menu) {
      menuNotice = '';
    }
    const changedGame = draft !== this.state.draft || street !== this.state.street || menu !== this.state.menu;
    const changedRangeSource = street !== this.state.street ||
      (['board', 'oopRange', 'ipRange', 'pot', 'oopStack', 'ipStack'] as const)
        .some(key => draft[key] !== this.state.draft[key]);
    if (changedGame) this.comparisonAudit = null;
    const source = this.state.deep;
    const changedBetting = source?.metadata.expanded &&
      (Object.keys(patch) as (keyof RiverDraft)[]).some(key => draft[key] !== this.state.draft[key]);
    const deep = changedRangeSource ? undefined : changedBetting ? { ...source, editedBetting: true } : source;
    const nextOptions = { ...this.state.options, ...options };
    if (deep) nextOptions.targetPotFraction = Math.min(nextOptions.targetPotFraction, DEFAULT_STUDY_TARGET);
    this.invalidate({ draft, street, menu, menuNotice, options: nextOptions, deep,
      appliedExpansions: changedGame ? [] : this.state.appliedExpansions,
      expansionBatchSizes: changedGame ? [] : this.state.expansionBatchSizes,
      adaptiveExpansionBatch: changedGame ? null : this.state.adaptiveExpansionBatch,
      lastExpansionCount: changedGame ? 0 : this.state.lastExpansionCount,
      notice: changedGame && this.state.appliedExpansions.length > 0
        ? 'Game inputs changed. The audited sizes were removed and your line is retained.'
        : this.state.path.length || this.state.unapplied.length
          ? 'The previous strategy is invalidated. Your line is kept and will be checked after solving.' : '' });
  }
  private invalidate(patch: Partial<StudyState>) {
    this.stop();
    this.set({ phase: 'dirty', snapshot: null, view: null, display: null, runtime: null, overrun: false, iterations: 0,
      error: null, canReuseUndo: false, reusedPolicyRuntime: false, ...clearedLive, ...clearedAudit, status: 'Inputs changed · solve the revised game', ...patch });
  }
  setStreet(street: StudyStreet) { this.edit({ board: this.state.draft.board.slice(0,streetCards[street]) }, street); }
  setMenu(menu: BettingMenu) {
    if (menu === this.state.menu) return;
    if (menu !== 'original') {
      try {
        const { reason } = configuredStudyGame(this.state.draft, this.state.street, menu);
        if (reason) { this.set({ menuNotice: reason }); return; }
      } catch (error) {
        if (!(error instanceof StudyInputError)) throw error;
        this.set({ menuNotice: 'Complete the game inputs before choosing a betting menu.' });
        return;
      }
    }
    this.edit({}, this.state.street, {}, menu);
  }
  solve(expectedGameKey?: string) {
    return this.startSolve(this.state.appliedExpansions, expectedGameKey);
  }
  private startSolve(appliedExpansions: ExpansionSize[], expectedGameKey?: string, trial?: ExpandedAudit,
    expansionBatchSizes = this.state.expansionBatchSizes, adaptiveExpansionBatch = this.state.adaptiveExpansionBatch) {
    if (studyBusy(this.state)) return false;
    this.started = this.now(); this.stop();
    this.desired = [...this.state.path, ...this.state.unapplied];
    try {
      const { game } = configuredStudyGame(this.state.draft, this.state.street, this.state.menu, appliedExpansions, expansionBatchSizes, adaptiveExpansionBatch);
      const revision = this.revision;
      this.activeGame = game;
      this.set({ phase: 'solving', snapshot: null, view: null, display: null, runtime: null, iterations: 0, overrun: false,
        error: null, canReuseUndo: false, reusedPolicyRuntime: false, ...clearedLive, ...clearedAudit, appliedExpansions, expansionBatchSizes, adaptiveExpansionBatch,
        lastExpansionCount: expansionBatchSizes.at(-1) ?? 0, notice: '', status: 'Starting local WebAssembly solver…' });
      this.transport.start(game, this.state.options, event => {
        if (revision !== this.revision) return;
        if (expectedGameKey && 'gameKey' in event && event.gameKey !== null && event.gameKey !== expectedGameKey) {
          this.stop();
          this.set({ phase: 'error', snapshot: null, view: null, display: null, runtime: null, overrun: false,
            error: { scope: 'solve', message: 'The solver returned a different game from the working-memory estimate.' },
            status: 'Solver stopped · no qualified strategy available' });
          return;
        }
        if (event.kind === 'complete') expectedGameKey = undefined;
        this.update(event, this.activeGame ?? game, trial);
      }, studyFlopInitialization(this.state));
      return true;
    } catch (error) {
      this.set({ phase: 'error', snapshot: null, view: null, display: null, ...clearedLive, ...clearedAudit, error: { message: error instanceof Error ? error.message : String(error), field: error instanceof StudyInputError ? error.field : undefined, scope: 'input' }, status: 'Check the game inputs' });
      return false;
    }
  }
  private show(view: RiverView, notice = '', patch: Partial<StudyState> = {}) {
    this.set({ ...patch, phase: 'ready', view, path: [...view.path], display: view.state.phase === 'decision' ? view : patch.display ?? this.state.display,
      error: null, notice, status: view.state.phase === 'fold' ? `${view.state.winner === 0 ? 'OOP' : 'IP'} wins by fold` : view.state.phase === 'showdown' ? 'Showdown · conditional range values, not a private-hand winner' : view.state.phase === 'chance' ? `Choose the ${streetName(view.state.board.length+1).toLowerCase()} · all continuations already solved` : `${streetName(view.state.board.length)} · ${view.state.toAct === 0 ? 'OOP' : 'IP'} to act` });
  }
  private update(event: RiverUpdate, game: PostflopGameSpec, trial?: ExpandedAudit) {
    if (event.kind === 'starting') return;
    if ('runtime' in event && event.runtime) {
      this.wasmWatermark = Math.max(this.wasmWatermark, event.runtime.wasmMemoryBytes, event.runtime.allocatorPeakBytes);
    } else if (event.kind === 'audit-unverified') {
      // If an interrupted audit has no allocation report, avoid racing a
      // second solver against unmeasured growth until the next fresh solve.
      this.wasmWatermark = Math.max(this.wasmWatermark, this.state.options.memoryBudgetBytes);
    }
    if (event.kind === 'live' || event.kind === 'live-unavailable') {
      if (!this.state.livePending || this.state.snapshot?.strategyKey !== event.strategyKey ||
          this.state.snapshot.gameKey !== event.gameKey) return;
      this.set(event.kind === 'live' ? { ...clearedLive, live: event.frame }
        : { ...clearedLive, liveError: event.reason });
      return;
    }
    if (event.kind === 'overrun') { this.set({ overrun: true }); return; }
    if (event.kind === 'cancelled') { this.cancel(); return; }
    if (event.kind === 'error') {
      this.clearRestoreWarning();
      const line = event.requestId !== undefined && !this.state.livePending;
      this.set({ phase: line ? 'ready' : 'error', error: { scope: line ? 'line' : 'solve', message: event.message },
        ...(!line ? { snapshot: null, view: null, display: null, canReuseUndo: false, ...clearedLive, ...clearedAudit } : {}), status: line ? 'Line unavailable · the last verified decision is unchanged' : 'Solver stopped · no qualified strategy available' });
    } else if (event.kind === 'audit-progress') {
      if (this.state.phase !== 'auditing' || this.state.auditCancelling) return;
      const checkpoint = event.checkpoint ? ` · NashConv ${event.checkpoint.quality.nashConvBb.toFixed(4)}bb` : '';
      this.set({ status: `Expanded reference training · ${event.iterations.toLocaleString()} updates${checkpoint}` });
    } else if (event.kind === 'audit-unverified') {
      if (this.state.phase !== 'auditing') return;
      this.set({ phase: 'ready', ...clearedAudit, auditUnverified: event.reason,
        status: event.reason === 'Audit cancelled' ? 'Expanded-tree audit cancelled' : 'Expanded-tree audit could not be verified' });
    } else if (event.kind === 'audit') {
      if (this.state.phase !== 'auditing') return;
      const adaptive = event.adaptive !== undefined;
      const { additions } = adaptive ? buildAdaptiveGame(game) : buildExpandedGame(game);
      const { size, opportunity, reason } = selectExpansion(game, event.audit, event.riverTrials, adaptive);
      const previous = this.comparisonAudit;
      const previousAudit = previous?.expandedGameKey === event.audit.expandedGameKey &&
        previous.expandedStrategyKey === event.audit.expandedStrategyKey ? previous : null;
      const label = adaptive ? 'Adaptive audit complete' : 'Expanded-tree audit complete';
      this.set({ phase: 'ready', ...clearedAudit, audit: event.audit, previousAudit, auditAdditions: additions, adaptiveAudit: event.adaptive ?? null,
        riverTrials: event.riverTrials ?? [], referenceOffer: event.retainedPolicy ?? null,
        recommendation: size, recommendationOpportunity: opportunity, recommendationReason: reason,
        status: previous && !previousAudit
          ? `${label} · comparison unavailable because the reference game or strategy changed`
          : label });
    } else if (event.kind === 'policy-activated') {
      const activation = this.pendingActivation;
      if (this.state.phase !== 'activating' || !activation) return;
      this.pendingActivation = null;
      this.activeGame = activation.next.game;
      this.cachedUndo = activation.undo;
      this.comparisonAudit = activation.next.state.previousAudit;
      const unapplied = this.desired.slice(event.view.path.length);
      this.show(event.view, unapplied.length > 0
        ? 'Some retained events are unavailable in this menu. The longest valid prefix is shown.'
        : 'The retained line was checked against the qualified strategy.', {
        ...activation.next.state, snapshot: event.snapshot, display: event.review ?? event.view, unapplied,
        runtime: { ...event.runtime, clientElapsedMs: this.now() - this.started }, iterations: event.snapshot.iterations,
        overrun: false, canReuseUndo: activation.undo !== null, reusedPolicyRuntime: true,
      });
    } else if (event.kind === 'policy-unavailable') {
      if (this.state.phase !== 'activating') return;
      this.pendingActivation = null;
      this.cachedUndo = null;
      this.set({ phase: 'ready', referenceOffer: null, canReuseUndo: false,
        notice: event.reason, status: 'The retained strategy could not be opened' });
    } else if (event.kind === 'progress') {
      this.set({ iterations: event.iterations, runtime: event.runtime, status: `Solving · ${event.iterations.toLocaleString()} updates${event.snapshot ? ` · NashConv ${event.snapshot.quality.nashConvBb.toFixed(4)}bb / target ${event.snapshot.quality.requestedTargetBb.toFixed(4)}bb` : event.iterations === 0 ? ' · preparing complete tree' : ' · training joint policy'}` });
    } else if (event.kind === 'complete') {
      this.set({ snapshot: event.snapshot, runtime: event.runtime, iterations: event.snapshot.iterations });
      // The optional river screen already evaluated this exact frozen strategy.
      // A different game, policy or reference must obtain its own audit.
      if (trial && trial.baseGameKey === event.snapshot.gameKey && trial.baseStrategyKey === event.snapshot.strategyKey &&
        trial.expandedGameKey === this.comparisonAudit?.expandedGameKey && trial.expandedStrategyKey === this.comparisonAudit.expandedStrategyKey) {
        this.set({ audit: trial, previousAudit: this.comparisonAudit, replayedTrial: true,
          auditAdditions: buildExpandedGame(game).additions });
      }
      this.show(event.view);
      if (this.desired.length) { this.set({ unapplied: [...this.desired] }); this.request(this.desired, true); }
    } else if (event.kind === 'view') {
      this.clearRestoreWarning();
      const restoring = this.restoring;
      const unapplied = restoring ? this.desired.slice(event.view.path.length) : [];
      this.set({ unapplied, ...(event.review ? { display: event.review } : {}) });
      this.show(event.view, unapplied.length ? `${unapplied.length} retained event(s) are not available in this game. The longest valid prefix is shown; choose a new branch or edit the configuration.` : restoring ? 'Retained line checked against the frozen strategy.' : '');
    }
  }
  /** A played hand has a separate cursor. Leaving it restores the original
   * study line and any retained audit offer without reconstructing a solve. */
  dealLive(hero: LiveSeat, heroKey?: number) {
    const { view, snapshot, phase, live, livePending } = this.state;
    if (!snapshot?.quality.qualified || phase !== 'ready' || livePending || live && !live.settlement ||
        view?.state.phase !== 'decision' || view.zeroReach) return false;
    return this.liveRequest({ kind: 'deal', hero, path: [...view.path], ...(heroKey === undefined ? {} : { heroKey }) });
  }
  actLive(actionId: string) {
    const { live, livePending } = this.state;
    if (!live || livePending || live.settlement || !live.actions.some(action => action.id === actionId)) return false;
    return this.liveRequest({ kind: 'act', actionId, path: [...live.path] });
  }
  private liveRequest(command: LiveCommand) {
    this.set({ livePending: true, liveError: null });
    try {
      this.transport.live(command);
      return true;
    } catch (error) {
      this.set({ ...clearedLive, liveError: error instanceof Error ? error.message : 'Hand unavailable' });
      return false;
    }
  }
  endLive() {
    if (!this.state.live && !this.state.livePending && !this.state.liveError) return;
    this.set(clearedLive);
    this.transport.endLive();
  }
  navigate(path: string[]) {
    if (studyBusy(this.state) || !this.state.snapshot) return false;
    return this.request(path);
  }
  private request(path: string[], restore = false) {
    this.desired = [...path]; this.restoring = restore;
    this.set({ phase: restore ? 'restoring' : 'navigating', error: null, ...(restore ? { status: 'Checking the retained line against the frozen strategy…' } : {}) });
    try {
      this.transport.view(path, restore);
      if (restore && studySolvePending(this.state) && !this.state.overrun) {
        // The transport’s solve timer ends on qualification. Retained-line
        // verification is still part of the wait for the first usable result.
        const remaining = 10_000 - (this.now() - this.started);
        if (remaining <= 0) this.set({ overrun: true });
        else this.restoreWarning = setTimeout(() => {
          this.restoreWarning = null;
          this.set({ overrun: true });
        }, remaining);
      }
      return true;
    }
    catch (error) { this.set({ phase: 'ready', error: { scope: 'line', message: String(error) }, status: 'Line unavailable · the last verified decision is unchanged' }); return false; }
  }
  act(id: string) {
    if (!this.state.view?.actions.some(a => a.id === id)) return false;
    return this.navigate([...this.state.path, id]);
  }
  chooseCard(card: number) {
    if (!this.state.view?.chanceCards.some(c => c.card === card)) return false;
    return this.navigate([...this.state.path, `card:${card}`]);
  }
  replaceCard(index: number, card: number) {
    if (studyBusy(this.state) || !this.state.snapshot || !this.state.path[index]?.startsWith('card:') || !Number.isInteger(card) || card < 0 || card > 51) return false;
    const path = [...this.state.path, ...this.state.unapplied];
    if (this.state.draft.board.includes(card) || path.some((id,i) => i !== index && id === `card:${card}`)) return false;
    path[index] = `card:${card}`; return this.request(path, true);
  }
  resetLine() {
    if (studyBusy(this.state)) return false;
    if (this.state.snapshot) return this.navigate([]);
    this.set({ path: [], unapplied: [], notice: '', error: null }); return true;
  }
  canAuditAdaptively() {
    const { street, menu, appliedExpansions, options, snapshot } = this.state;
    return street === 'flop' && menu === 'original' && appliedExpansions.length === 0 &&
      options.targetPotFraction === 0.005 && snapshot?.quality.qualified === true &&
      snapshot.quality.requestedPotFraction === options.targetPotFraction;
  }
  audit(adaptive = false) {
    if (this.state.phase !== 'ready' || studyBusy(this.state) || !this.state.snapshot) return false;
    if (adaptive && !this.canAuditAdaptively()) return false;
    this.cachedUndo = null;
    this.set({ phase: 'auditing', ...clearedLive, ...clearedAudit, canReuseUndo: false, error: null,
      status: adaptive ? 'Auditing selected flop sizes…' : 'Auditing the qualified strategy in an expanded tree…' });
    try {
      if (adaptive) this.transport.audit(true);
      else this.transport.audit();
      return true;
    } catch (error) {
      this.set({ phase: 'ready', auditUnverified: error instanceof Error ? error.message : String(error),
        status: 'Expanded-tree audit could not be verified' });
      return false;
    }
  }
  cancelAudit() {
    if (this.state.phase !== 'auditing' || this.state.auditCancelling) return false;
    this.set({ auditCancelling: true, status: 'Cancelling the expanded-tree audit…' });
    const sent = this.transport.cancelAudit();
    if (!sent && this.state.phase === 'auditing') {
      this.set({ phase: 'ready', ...clearedAudit, auditUnverified: 'Audit cancelled', status: 'Expanded-tree audit cancelled' });
    }
    return sent;
  }
  applyRecommendation() {
    const { phase, audit, adaptiveAudit, recommendation, appliedExpansions, expansionBatchSizes, adaptiveExpansionBatch, snapshot } = this.state;
    if (phase !== 'ready' || !audit || !recommendation || !snapshot || audit.baseStrategyKey !== snapshot.strategyKey ||
      audit.baseGameKey !== snapshot.gameKey) return false;
    const previous = this.comparisonAudit;
    this.comparisonAudit = audit;
    const trial = this.state.riverTrials.find(({ size }) => size.actor === recommendation.actor &&
      size.kind === recommendation.kind && size.basisPoints === recommendation.basisPoints);
    if (this.startSolve([...appliedExpansions, recommendation], trial?.snapshot.gameKey, trial?.audit,
      [...expansionBatchSizes, 1], adaptiveAudit ? expansionBatchSizes.length : adaptiveExpansionBatch)) return true;
    this.comparisonAudit = previous;
    return false;
  }
  chooseReference() {
    const { phase, snapshot, audit, adaptiveAudit, referenceOffer, appliedExpansions, expansionBatchSizes, adaptiveExpansionBatch } = this.state;
    if (phase !== 'ready' || studyBusy(this.state) || !snapshot || !this.activeGame || !audit || !referenceOffer ||
      audit.baseGameKey !== snapshot.gameKey || audit.baseStrategyKey !== snapshot.strategyKey) return false;
    const { additions, audit: comparedAudit } = referenceOffer;
    const game = applyExpansionBatch(this.activeGame, additions, adaptiveAudit !== null);
    const next: SavedPolicy = {
      game, snapshot: referenceOffer.snapshot,
      state: {
        ...this.state, ...clearedLive, ...clearedAudit, appliedExpansions: [...appliedExpansions, ...additions],
        expansionBatchSizes: [...expansionBatchSizes, additions.length], lastExpansionCount: additions.length,
        adaptiveExpansionBatch: adaptiveAudit ? expansionBatchSizes.length : adaptiveExpansionBatch,
        audit: comparedAudit ?? referenceComparison(referenceOffer.snapshot), previousAudit: audit, reusedOffer: true,
        adaptiveAudit, auditAdditions: adaptiveAudit ? additions : comparedAudit ? buildExpandedGame(game).additions : [],
      },
    };
    return this.activatePolicy(next, { game: this.activeGame, snapshot, state: { ...this.state, view: null, display: null } });
  }
  private activatePolicy(next: SavedPolicy, undo: SavedPolicy | null) {
    this.pendingActivation = { next, undo };
    this.desired = [...this.state.path, ...this.state.unapplied];
    this.started = this.now();
    this.set({ phase: 'activating', error: null, status: 'Loading the retained strategy for the revised menu…' });
    try {
      this.transport.activatePolicy(next.game, next.snapshot, this.desired);
      return true;
    } catch (error) {
      this.pendingActivation = null;
      this.cachedUndo = null;
      this.set({ phase: 'ready', referenceOffer: null, canReuseUndo: false,
        notice: error instanceof Error ? error.message : String(error), status: 'Retained strategy unavailable' });
      return false;
    }
  }
  resetExpansions() {
    if (studyBusy(this.state) || this.state.appliedExpansions.length === 0) return false;
    this.comparisonAudit = null;
    this.invalidate({ appliedExpansions: [], expansionBatchSizes: [], adaptiveExpansionBatch: null, lastExpansionCount: 0,
      notice: 'Audited sizes removed. Solve the selected menu to check your retained line.' });
    return true;
  }
  undoLastExpansion() {
    const { phase, appliedExpansions, expansionBatchSizes, adaptiveExpansionBatch, lastExpansionCount, audit } = this.state;
    if (phase !== 'ready' || studyBusy(this.state) || appliedExpansions.length === 0) return false;
    if (this.cachedUndo) return this.activatePolicy(this.cachedUndo, null);
    const previous = this.comparisonAudit;
    this.comparisonAudit = audit;
    const remaining = expansionBatchSizes.slice(0, -1);
    const adaptiveBatch = adaptiveExpansionBatch !== null && adaptiveExpansionBatch < remaining.length ? adaptiveExpansionBatch : null;
    if (this.startSolve(appliedExpansions.slice(0, -lastExpansionCount), undefined, undefined, remaining, adaptiveBatch)) return true;
    this.comparisonAudit = previous;
    return false;
  }
  retry(expectedGameKey?: string) { if (studyBusy(this.state)) return false; return this.state.error?.scope === 'line' ? this.request(this.desired, this.restoring) : this.solve(expectedGameKey); }
  addSize(text: string) {
    if (studyBusy(this.state) || !this.state.snapshot || !this.state.view) return false;
    try { const patch = addStudySize(this.state.draft, this.state.view, text); this.edit(patch, this.state.street, {}, 'original'); this.set({ notice: 'Size added to the Custom tree. Solve the revised game before using it; the previous line is retained.' }); return true; }
    catch (error) { this.set({ error: { scope: 'size', field: 'customSize', message: error instanceof Error ? error.message : String(error) } }); return false; }
  }
  markResultFrame() {
    if (this.state.phase === 'ready' && this.state.runtime && this.state.runtime.clientElapsedMs === undefined) this.set({ runtime: { ...this.state.runtime, clientElapsedMs: this.now()-this.started } });
  }
  cancel() {
    this.stop(); this.set({ phase: 'cancelled', snapshot: null, view: null, display: null, runtime: null, iterations: 0, overrun: false, error: null, canReuseUndo: false, reusedPolicyRuntime: false, ...clearedLive, ...clearedAudit, status: 'Solve cancelled · computation released · inputs and line retained' });
  }
  dispose() { this.revision++; this.clearRestoreWarning(); this.transport.dispose(); }
}
