import { RiverClient, type RiverUpdate } from './client';
import { RIVER_MENU_REASON, type BettingMenu } from './menus';
import { addStudySize, configuredStudyGame, initialRiverDraft, streetCards, streetName, StudyInputError, type RiverDraft, type StudyStreet } from './study';
import type { RiverOptions, RiverRuntime, RiverSnapshot, RiverView } from './types';
import { DEFAULT_STUDY_TARGET } from './quality';

type Transport = Pick<RiverClient, 'start' | 'view' | 'cancel' | 'dispose'>;
export interface StudyState {
  draft: RiverDraft; street: StudyStreet; menu: BettingMenu; menuNotice: string; options: RiverOptions;
  phase: 'idle' | 'dirty' | 'solving' | 'restoring' | 'ready' | 'navigating' | 'cancelled' | 'error';
  snapshot: RiverSnapshot | null; view: RiverView | null; display: RiverView | null;
  path: string[]; unapplied: string[]; runtime: RiverRuntime | null; iterations: number; overrun: boolean;
  status: string; notice: string; error: { message: string; field?: keyof RiverDraft | 'customSize'; scope: 'input' | 'solve' | 'line' | 'size' } | null;
}
export const studyBusy = (s: StudyState) => s.phase === 'solving' || s.phase === 'restoring' || s.phase === 'navigating';
export const studySolvePending = (s: StudyState) => s.phase === 'solving'
  || s.phase === 'restoring' && s.runtime !== null && s.runtime.clientElapsedMs === undefined;

/** Owns one editable study and one worker. UI and tests use the same interface;
 * no model/manifest, storage, React or private hand is needed. */
export class PostflopStudy {
  private state: StudyState = {
    draft: structuredClone(initialRiverDraft), street: 'river', menu: 'original', menuNotice: '', options: { targetPotFraction: DEFAULT_STUDY_TARGET, memoryBudgetBytes: 536870912 },
    phase: 'idle', snapshot: null, view: null, display: null, path: [], unapplied: [], runtime: null, iterations: 0, overrun: false,
    status: 'Configure a postflop game, then solve', notice: '', error: null,
  };
  private listeners = new Set<() => void>();
  private revision = 0;
  private desired: string[] = [];
  private restoring = false;
  private started = 0;
  private restoreWarning: ReturnType<typeof setTimeout> | null = null;
  constructor(private transport: Transport = new RiverClient(), private now: () => number = () => performance.now()) {}
  getSnapshot = () => this.state;
  subscribe = (listener: () => void) => { this.listeners.add(listener); return () => { this.listeners.delete(listener); }; };
  private set(patch: Partial<StudyState>) { this.state = { ...this.state, ...patch }; this.listeners.forEach(l => l()); }
  private clearRestoreWarning() {
    if (this.restoreWarning !== null) clearTimeout(this.restoreWarning);
    this.restoreWarning = null;
  }
  private stop() { this.revision++; this.clearRestoreWarning(); this.transport.cancel(); }
  edit(patch: Partial<RiverDraft>, street = this.state.street, options: Partial<RiverOptions> = {}, menu = this.state.menu) {
    this.stop();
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
    this.set({ draft, street, menu, menuNotice, options: { ...this.state.options, ...options }, phase: 'dirty',
      snapshot: null, view: null, display: null, runtime: null, overrun: false, iterations: 0, error: null,
      status: 'Inputs changed · solve the revised game', notice: 'The previous strategy is invalidated. Your line is kept and will be checked after solving.' });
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
    if (studyBusy(this.state)) return false;
    this.started = this.now(); this.stop();
    this.desired = [...this.state.path, ...this.state.unapplied];
    try {
      const { game } = configuredStudyGame(this.state.draft, this.state.street, this.state.menu), revision = this.revision;
      this.set({ phase: 'solving', snapshot: null, view: null, display: null, runtime: null, iterations: 0, overrun: false, error: null, notice: '', status: 'Starting local WebAssembly solver…' });
      this.transport.start(game, this.state.options, event => {
        if (revision !== this.revision) return;
        if (expectedGameKey && 'gameKey' in event && event.gameKey !== null && event.gameKey !== expectedGameKey) {
          this.stop();
          this.set({ phase: 'error', snapshot: null, view: null, display: null, runtime: null, overrun: false,
            error: { scope: 'solve', message: 'The solver returned a different game from the working-memory estimate.' },
            status: 'Solver stopped · no qualified strategy available' });
          return;
        }
        this.update(event);
      });
      return true;
    } catch (error) {
      this.set({ phase: 'error', snapshot: null, view: null, display: null, error: { message: error instanceof Error ? error.message : String(error), field: error instanceof StudyInputError ? error.field : undefined, scope: 'input' }, status: 'Check the game inputs' });
      return false;
    }
  }
  private show(view: RiverView, notice = '') {
    this.set({ phase: 'ready', view, path: [...view.path], display: view.state.phase === 'decision' ? view : this.state.display,
      error: null, notice, status: view.state.phase === 'fold' ? `${view.state.winner === 0 ? 'OOP' : 'IP'} wins by fold` : view.state.phase === 'showdown' ? 'Showdown · conditional range values, not a private-hand winner' : view.state.phase === 'chance' ? `Choose the ${streetName(view.state.board.length+1).toLowerCase()} · all continuations already solved` : `${streetName(view.state.board.length)} · ${view.state.toAct === 0 ? 'OOP' : 'IP'} to act` });
  }
  private update(event: RiverUpdate) {
    if (event.kind === 'starting') return;
    if (event.kind === 'overrun') { this.set({ overrun: true }); return; }
    if (event.kind === 'cancelled') { this.cancel(); return; }
    if (event.kind === 'error') {
      this.clearRestoreWarning();
      const line = event.requestId !== undefined;
      this.set({ phase: line ? 'ready' : 'error', error: { scope: line ? 'line' : 'solve', message: event.message },
        ...(!line ? { snapshot: null, view: null, display: null } : {}), status: line ? 'Line unavailable · the last verified decision is unchanged' : 'Solver stopped · no qualified strategy available' });
    } else if (event.kind === 'progress') {
      this.set({ iterations: event.iterations, runtime: event.runtime, status: `Solving · ${event.iterations.toLocaleString()} updates${event.snapshot ? ` · NashConv ${event.snapshot.quality.nashConvBb.toFixed(4)}bb / target ${event.snapshot.quality.requestedTargetBb.toFixed(4)}bb` : event.iterations === 0 ? ' · preparing complete tree' : ' · training joint policy'}` });
    } else if (event.kind === 'complete') {
      this.set({ snapshot: event.snapshot, runtime: event.runtime, iterations: event.snapshot.iterations });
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
    this.stop(); this.set({ phase: 'cancelled', snapshot: null, view: null, display: null, runtime: null, iterations: 0, overrun: false, error: null, status: 'Solve cancelled · computation released · inputs and line retained' });
  }
  dispose() { this.revision++; this.clearRestoreWarning(); this.transport.dispose(); }
}
