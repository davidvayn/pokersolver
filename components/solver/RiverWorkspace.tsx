'use client';

import { useEffect, useMemo, useRef, useState, useSyncExternalStore, type CSSProperties, type FormEvent, type ReactNode } from 'react';
import { ChevronDown, Play, Settings2 } from 'lucide-react';
import { CardGrid, CardSlots } from '@/components/board/CardPicker';
import { PokerCard } from '@/components/cards/PokerCard';
import { ExpandedTreeAudit, expansionSizeLabel } from '@/components/solver/ExpandedTreeAudit';
import { StudyPreflop } from '@/components/solver/StudyPreflop';
import { DeepSetupSummary } from '@/components/solver/DeepSetup';
import { RangePreview } from './RangePreview';
import { LiveTrainer } from '@/components/solver/LiveTrainer';
import { cardToStr } from '@/lib/cards';
import { StrategyView, colorForActions } from '@/components/solver/SolverResults';
import { Select } from '@/components/ui/Select';
import { BETTING_MENUS, prepareBettingMenu, RIVER_MENU_REASON, type BettingMenu } from '@/lib/postflop/menus';
import { previewGame } from '@/lib/postflop/preview';
import { EXPANDED_STUDY_BUDGET, PostflopStudy, studyBusy, studyFlopInitialization, studySolvePending, usesExpandedChartTree } from '@/lib/postflop/session';
import { DEEP_QUALITY_PRESETS, STUDY_QUALITY_PRESETS } from '@/lib/postflop/quality';
import { actionLabel, configuredStudyGame, fastFlopExample, flopExample, pathEventLabel, riverStrategy, streetCards, streetName, type RiverDraft, type StudyStreet } from '@/lib/postflop/study';
import type { CoreSize, FlopInitialization, PostflopGameSpec, RiverOptions } from '@/lib/postflop/types';

const control = 'min-h-11 sm:min-h-9 w-full min-w-0 rounded border border-border bg-surface px-3 py-2 text-sm text-fg focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent';
const button = 'min-h-11 rounded border border-border px-3 text-sm focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent disabled:opacity-40';
function Field({ name, value, onChange, id, invalid }: { name: string; value: string; onChange: (value: string) => void; id: string; invalid?: boolean }) {
  return <label className="grid min-w-0 gap-1 text-xs text-muted">{name}<input id={id} className={control} value={value} aria-invalid={invalid || undefined} aria-describedby={invalid ? 'study-error' : undefined} onChange={e => onChange(e.target.value)} /></label>;
}
function sizeList(sizes: CoreSize[], unitsPerBb: number): string {
  return sizes.map(size => size.kind === 'pot' ? `${size.basisPoints / 100}%` : `to ${size.chips / unitsPerBb}bb`).join(', ') || 'none';
}
function EffectiveMenus({ game }: { game: PostflopGameSpec }) {
  const { betting, unitsPerBb } = game;
  const firstStreet = game.board.length - 3;
  return <div className="space-y-2 text-xs">
    <p className="font-semibold">Effective betting sizes</p>
    <ul className="grid gap-2 md:grid-cols-3" aria-label="Effective betting sizes by street">
      {betting.streets.slice(firstStreet).map(({ bets, raises }, index) => <li key={index} className="min-w-0 rounded border border-border p-2">
        <p className="font-medium">{streetName(firstStreet + index + 3)}</p>
        {([0, 1] as const).map(seat => <p key={seat} className="break-words text-muted">
          {seat === 0 ? 'OOP' : 'IP'} bets {sizeList(bets[seat], unitsPerBb)} · regular raises {betting.maxRaises === 0 ? 'none' : sizeList(raises[seat], unitsPerBb)}
        </p>)}
      </li>)}
    </ul>
    <p className="text-muted">Minimum bet {betting.minBet / unitsPerBb}bb · {betting.maxRaises === null ? 'no configured raise limit' : `${betting.maxRaises} ${betting.maxRaises === 1 ? 'raise' : 'raises'} per street`} · automatic all-ins {betting.includeAllIn ? 'included when legal' : 'off, fixed targets still cap at the effective stack'}. Wagers still follow minimums, reopening and effective caps.</p>
  </div>;
}

type PreviewResult = Awaited<ReturnType<typeof previewGame>>;
type PreviewReply = { initialization?: FlopInitialization; game: PostflopGameSpec; options: RiverOptions } & ({ result: PreviewResult } | { error: string });

export function RiverWorkspace({ modes }: { modes?: ReactNode } = {}) {
  const [study] = useState(() => new PostflopStudy());
  const state = useSyncExternalStore(study.subscribe, study.getSnapshot, study.getSnapshot);
  const { draft, street, menu, menuNotice, appliedExpansions, expansionBatchSizes, adaptiveExpansionBatch, options, snapshot, view, path, unapplied, runtime, iterations, overrun, status, error, notice } = state;
  const busy = studySolvePending(state);
  const menuPending = state.phase === 'auditing' || state.phase === 'activating';
  const viewPending = menuPending || state.phase === 'navigating' || state.phase === 'restoring';
  const display = useMemo(() => state.display ? riverStrategy(state.display) : null, [state.display]);
  const [configOpen, setConfigOpen] = useState(true);
  const [fromPreflop, setFromPreflop] = useState(false);
  const [panel, setPanel] = useState<'sizing' | 'wagers' | 'limits' | 'details' | null>(null);
  const [playing, setPlaying] = useState(false);
  const [showSize, setShowSize] = useState(false);
  const [customSize, setCustomSize] = useState('');
  const [cardEdit, setCardEdit] = useState<number | null>(null);
  const [previewReply, setPreviewReply] = useState<PreviewReply | null>(null);
  const statusRef = useRef<HTMLParagraphElement>(null);
  const errorRef = useRef<HTMLDivElement>(null);
  const configured = useMemo(() => {
    try { return configuredStudyGame(draft, street, menu, appliedExpansions, expansionBatchSizes, adaptiveExpansionBatch); }
    catch { return null; }
  }, [draft, street, menu, appliedExpansions, expansionBatchSizes, adaptiveExpansionBatch]);
  const game = configured?.game;
  const initialization = studyFlopInitialization(state);
  const preview = previewReply && previewReply.initialization === initialization && previewReply.game === game && previewReply.options === options ? previewReply : null;
  const plan = preview && 'result' in preview ? preview.result : null;
  const previewPending = !!game && !preview;
  const menuOptions = BETTING_MENUS.map(option => {
    if (option.value === 'original') return option;
    const reason = configured ? prepareBettingMenu(configured.custom, option.value).reason : 'Complete the game inputs to choose this menu.';
    return reason ? { ...option, disabled: true, description: reason } : option;
  });
  useEffect(() => {
    if (!game || !configOpen || fromPreflop || busy || menuPending || preview) return;
    const controller = new AbortController();
    const timer = setTimeout(async () => {
      try {
        const result = await previewGame(game, options, controller.signal, initialization);
        if (!controller.signal.aborted) setPreviewReply({ game, options, initialization, result });
      } catch (error) {
        if (!controller.signal.aborted) setPreviewReply({ game, options, initialization, error: error instanceof Error ? error.message : String(error) });
      }
    }, 250);
    return () => { clearTimeout(timer); controller.abort(); };
  }, [game, options, initialization, configOpen, fromPreflop, busy, menuPending, preview]);
  useEffect(() => () => study.dispose(), [study]);
  useEffect(() => { if (!snapshot) setCardEdit(null); }, [snapshot]);
  useEffect(() => {
    if (!snapshot) return;
    setShowSize(false);
    setConfigOpen(false);
    setFromPreflop(false);
  }, [snapshot]);
  useEffect(() => {
    if (!snapshot || state.phase !== 'ready' || runtime?.clientElapsedMs !== undefined) return;
    const frame = requestAnimationFrame(() => study.markResultFrame());
    return () => cancelAnimationFrame(frame);
  }, [snapshot, study, state.phase, runtime?.clientElapsedMs]);
  useEffect(() => { if (error) { if (error.scope === 'input' || error.scope === 'solve') setConfigOpen(true); errorRef.current?.focus(); } }, [error]);
  useEffect(() => { if (state.phase === 'ready') statusRef.current?.focus({ preventScroll: true }); }, [state.phase, view]);
  function change<K extends keyof RiverDraft>(key: K, value: RiverDraft[K]) { study.edit({ [key]: value }); setCardEdit(null); if (key === 'board') setConfigOpen(true); }
  const field = (key: keyof RiverDraft, name: string) => <Field key={key} id={`study-${key}`} name={name} value={String(draft[key])} invalid={error?.field === key} onChange={v => study.edit({ [key]: v })} />;
  function solve(e: FormEvent) {
    e.preventDefault();
    if (fromPreflop || studyBusy(state) || previewPending || plan?.fits === false) return;
    setPlaying((e.nativeEvent as SubmitEvent).submitter?.getAttribute('value') === 'play');
    setCardEdit(null); study.solve(plan?.gameKey);
  }
  function applyRecommendation() {
    setCardEdit(null);
    if (study.applyRecommendation()) statusRef.current?.focus({ preventScroll: true });
  }
  function chooseReference() {
    setCardEdit(null);
    if (study.chooseReference()) statusRef.current?.focus({ preventScroll: true });
  }
  function navigate(next: string[]) { setCardEdit(null); study.navigate(next); }
  function focusField(key = error?.field) {
    if (!key) return;
    if (key === 'customSize') setShowSize(true);
    else {
      setConfigOpen(true);
      setFromPreflop(false);
      if (['oopWager','ipWager','lastFullRaise','raises','actor','oopActed','ipActed'].includes(key)) setPanel('wagers');
      else if (/Bet|Raise|^allIn/.test(key)) setPanel('sizing');
    }
    requestAnimationFrame(() => { const el = document.getElementById(`study-${key}`); const details = el?.closest('details'); if (details) details.open = true; el?.focus(); });
  }
  const actions = view?.actions ?? [];
  const label = (action: (typeof actions)[number]) => actionLabel(action, 1000, view?.state);
  const colors = colorForActions(actions.map(label));
  const quality = snapshot?.quality;
  const expandedChart = usesExpandedChartTree(state);
  const budgetLabel = options.memoryBudgetBytes === EXPANDED_STUDY_BUDGET ? '4 GB' : `${options.memoryBudgetBytes / 1048576} MiB`;
  const menuLabel = expandedChart ? 'Adaptive + raises' : BETTING_MENUS.find(item => item.value === menu)?.label;
  const addedSizeLabel = appliedExpansions.length === 1 ? expansionSizeLabel(appliedExpansions[0]) : `${appliedExpansions.length} audited sizes`;
  const undoLabel = state.lastExpansionCount > 1 ? 'Undo last menu change' : 'Undo last size';
  const clientTiming = state.reusedPolicyRuntime ? 'to switch strategies and verify the line' : 'form submission to first usable result frame';
  const workerTiming = state.reusedPolicyRuntime ? 'recorded by the worker when preparing this policy' : 'inside worker including asset initialization, preparation, training, qualification and first view';
  const canPlay = snapshot?.quality.qualified && state.phase === 'ready' && view?.state.phase === 'decision' && !view.zeroReach;
  if (playing && canPlay) return <>{modes}<LiveTrainer study={study} state={state}
    initialHero={path.length ? undefined : state.deep?.hero} decisionCheckSource={study.decisionSource(state)} onReturn={playedLine => {
    study.endLive();
    setPlaying(false);
    if (playedLine) study.navigate(playedLine);
    else requestAnimationFrame(() => statusRef.current?.focus());
  }} /></>;
  const configButton = (id: NonNullable<typeof panel>, text: string) => (
    <button type="button" aria-expanded={panel === id} aria-controls={`study-${id}`}
      onClick={() => setPanel(panel === id ? null : id)}
      className="inline-flex min-h-10 items-center gap-1 text-sm text-muted hover:text-fg focus-visible:ring-2 focus-visible:ring-accent aria-expanded:text-accent">
      {text}<ChevronDown aria-hidden="true" className={`size-3.5 ${panel === id ? 'rotate-180' : ''}`} />
    </button>
  );
  const preparing = configOpen && fromPreflop;
  const statusInToolbar = !!quality && !!view && state.phase === 'ready';
  const statusHidden = statusInToolbar || state.phase === 'idle' || state.phase === 'dirty';
  const disabled = studyBusy(state) || previewPending || plan?.fits === false;
  const rangesToggle = (deep: boolean, text: string) => (
    <button type="button" aria-label={text} aria-pressed={fromPreflop === deep} disabled={studyBusy(state)}
      onClick={() => { setFromPreflop(deep); setPanel(null); }}
      className="min-h-10 rounded px-2 text-sm font-medium text-muted hover:text-fg focus-visible:ring-2 focus-visible:ring-accent aria-pressed:bg-surface-2 aria-pressed:text-fg">
      <span className="hidden sm:inline">{text}</span><span className="sm:hidden">{deep ? 'Preflop' : 'Custom'}</span>
    </button>
  );
  return <section data-solver-workspace data-river-workspace className="solver-workspace solver-study-workspace min-w-0 space-y-2 text-fg">
    <h1 className="sr-only">Postflop study</h1>
    <div className="flex flex-wrap items-center gap-x-3 border-b border-border">
      {modes}
      {configOpen && <div role="group" aria-label="Starting ranges" className="flex gap-1">
        {rangesToggle(false, 'Custom ranges')}{rangesToggle(true, 'From preflop')}
      </div>}
      <div className="ml-auto flex flex-wrap items-center gap-2 empty:hidden">
        {canPlay && !preparing && <button type="button" aria-label="Play this spot" className="study-button-primary" onClick={() => {
          setCardEdit(null); setPlaying(true);
        }}>Play<span className="hidden sm:inline">this spot</span></button>}
        {(snapshot || !configOpen) && <button type="button" aria-label={configOpen ? 'Close settings' : 'Configure game'} className={`${button} inline-flex items-center gap-2`} aria-expanded={configOpen} aria-controls="river-configuration"
          onClick={() => setConfigOpen(v => !v)}><Settings2 className="size-4" aria-hidden="true" /><span className="hidden sm:inline">{configOpen ? 'Close settings' : 'Configure game'}</span></button>}
      </div>
    </div>
    <div id="river-configuration" hidden={!configOpen}>
      {configOpen && fromPreflop && <StudyPreflop inline study={study} state={state} onLoad={action => {
        setFromPreflop(false);
        setCardEdit(null);
        setPlaying(action === 'play');
        if (action !== 'load') study.solve();
      }} />}
      <form hidden={fromPreflop} onSubmit={solve} className="min-w-0">
        <div className="solver-spot-toolbar">
          <div className="solver-settings solver-study-settings">
            <div className="solver-settings-heading">
              <span className="ui-field-label">Starting board</span>
              <Select hideLabel label="Starting street" value={street} onChange={value => { study.setStreet(value as StudyStreet); setCardEdit(null); }}
                options={[{ value: 'river', label: 'River' }, { value: 'turn', label: 'Turn' }, { value:'flop',label:'Flop' }]} />
            </div>
            <div id="study-board" aria-label="Starting board" tabIndex={-1} className="solver-settings focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent"><div className="solver-board">{state.deep ? (
              <div className="flex gap-1" aria-label="Starting board">{draft.board.map(card => <PokerCard key={card} card={card} size="xl" />)}</div>
            ) : <CardSlots count={streetCards[street]} cards={draft.board} used={new Set(draft.board)} onChange={cards => change('board', cards)} size="xl" />}</div></div>
          </div>
          <div className="grid min-w-0 content-start gap-2">
            <div className="grid min-w-0 gap-2 sm:grid-cols-2">
              {(['oop', 'ip'] as const).map(p => <label key={p} className="grid min-w-0 gap-1 text-xs text-muted">{p.toUpperCase()} weighted range<textarea rows={1} id={`study-${p}Range`} className={`${control} h-11 resize-y font-mono text-[13px] leading-5`} value={draft[`${p}Range`]} aria-invalid={error?.field === `${p}Range` || undefined} aria-describedby={error?.field === `${p}Range` ? 'study-error' : undefined} onChange={e => change(`${p}Range`, e.target.value)} spellCheck={false} /></label>)}
            </div>
            <div className="flex flex-wrap items-end gap-2">
              <div className="grid min-w-0 flex-[1_1_21rem] grid-cols-3 items-end gap-2">
                {field('pot', 'Pot before current wagers (bb)')}
                {field('oopStack', 'OOP stack behind (bb)')}
                {field('ipStack', 'IP stack behind (bb)')}
              </div>
              <div className="flex flex-wrap gap-2">
                <button type="submit" className="study-button-primary" aria-label={`Solve ${street === 'flop' ? 'flop + turn + river' : street === 'turn' ? 'turn + river' : 'river'} game`} disabled={disabled}>Solve {street}</button>
                {!path.length && !unapplied.length && <button type="submit" value="play" className="study-button-secondary" disabled={disabled}><Play className="size-4" aria-hidden="true" />Solve and play</button>}
              </div>
            </div>
          </div>
        </div>
        <div className="flex flex-wrap items-center justify-between gap-x-4 gap-y-1">
          <div className="flex flex-wrap items-center gap-x-4">
            {configButton('sizing', `Bet sizes · ${menuLabel}`)}
            {configButton('wagers', 'Betting state')}
            {configButton('limits', `NashConv ${options.targetPotFraction * 100}% · ${budgetLabel}`)}
            {configButton('details', 'Game details')}
          </div>
          <div aria-label="Solve preview" role="status" aria-atomic="true" className="min-w-0 text-xs text-muted">
            {previewPending ? <p>Checking legal starting actions and estimating working memory…</p> : plan && game ? <>
              <p className={plan.fits ? 'sr-only' : undefined}>{game.toAct === 0 ? 'OOP' : 'IP'} · {plan.rootActions.map(action => actionLabel(action, game.unitsPerBb, game)).join(' · ')} <span className="ml-2 tabular-nums">≈{(plan.estimatedPeakBytes / 1048576).toFixed(1)} MiB</span></p>
              {plan.fits === false && <p className="font-medium text-fg">The configured tree exceeds the selected budget. Choose a smaller betting menu where available, edit the sizes or explicitly raise the budget.</p>}
            </> : preview && 'error' in preview ? <p>Estimate unavailable. {preview.error} {/^(?:tree-limit|memory-budget):/.test(preview.error) ? 'Choose a smaller betting menu where available, edit the sizes or review the budget.' : 'Review the configuration or try solving to see any input or resource error.'}</p> : <p>Complete the game inputs to preview legal actions and working memory.</p>}
          </div>
        </div>
        <div id="study-sizing" hidden={panel !== 'sizing'} className="space-y-2 border-y border-border py-2">
          <div className="space-y-1">
            <Select label="Betting menu" value={menu} options={menuOptions} onChange={value => { study.setMenu(value as BettingMenu); setCardEdit(null); }} />
            <p className="text-xs text-muted">{menu === 'original' ? 'Custom uses the sizes entered below. Smaller menus keep the cards, ranges and current wagers and limit later betting choices.' : 'NashConv covers only the sizes shown below. Omitted bets may matter, especially with deep stacks. Choose Custom to restore the sizes you entered.'}</p>
            {street === 'river' && !menuNotice && <p className="text-xs text-muted">{RIVER_MENU_REASON}</p>}
            {menuNotice && <p role="status" className="text-xs text-muted">{menuNotice}</p>}
            {appliedExpansions.length > 0 && <div className="flex flex-wrap items-center gap-2">
              <p className="min-w-0 text-xs">Added to {menuLabel} from audit · {appliedExpansions.map(expansionSizeLabel).join(' · ')}</p>
              <button type="button" className={button} disabled={studyBusy(state)} onClick={() => study.resetExpansions()}>Remove audited sizes</button>
            </div>}
          </div>
          {street === 'flop' && <fieldset className="grid gap-3 grid-cols-2 lg:grid-cols-4"><legend className="mb-2 text-sm font-medium">Flop sizes</legend>
            {(['flopOopBet','flopIpBet','flopOopRaise','flopIpRaise'] as const).map(key => field(key, `Flop ${key.startsWith('flopOop')?'OOP':'IP'} ${key.endsWith('Bet')?'bets':'raises'}`))}
          </fieldset>}
          {street !== 'river' && <fieldset className="grid gap-3 grid-cols-2 lg:grid-cols-4"><legend className="mb-2 text-sm font-medium">Turn sizes</legend>
            {(['turnOopBet', 'turnIpBet', 'turnOopRaise', 'turnIpRaise'] as const).map(key => field(key, `Turn ${key.startsWith('turnOop') ? 'OOP' : 'IP'} ${key.endsWith('Bet') ? 'bets' : 'raises'}`))}
          </fieldset>}
          <fieldset className="grid gap-3 grid-cols-2 lg:grid-cols-4"><legend className="mb-2 text-sm font-medium">River sizes</legend>
            {(['oopBet', 'ipBet', 'oopRaise', 'ipRaise'] as const).map(key => field(key, `River ${key.startsWith('oop') ? 'OOP' : 'IP'} ${key.endsWith('Bet') ? 'bets' : 'raises'}`))}
          </fieldset>
          {expandedChart && !draft.allIn && <p className="text-xs text-muted">The fixed {draft.oopStack}bb targets include all-in openings on every street and all-in raises on the flop. Enabling automatic all-ins also allows later all-in raises.</p>}
          <p className="text-xs text-muted">Up to three regular sizes per grid, e.g. 33%,75%,125% or 8bb. Fixed sizes are street-local wager-to targets; pot raises use the pot after calling.</p>
          <div className="grid gap-3 sm:grid-cols-3">{field('minBet', 'Minimum opening bet (bb)')}{field('maxRaises', 'Maximum raises after opening bet')}<label className="flex min-h-11 items-center gap-2 text-sm"><input type="checkbox" checked={draft.allIn} onChange={e => change('allIn', e.target.checked)} />Include effective all-in</label></div>
          <p className="text-xs text-muted">Leave the raise limit blank for no configured limit. Empty size grids allow check/call/fold and the optional all-in; minimum-raise and effective-stack rules still apply.</p>
        </div>
        <div id="study-wagers" hidden={panel !== 'wagers'} className="border-y border-border py-3">
          <h2 className="sr-only">Current betting state</h2>
          <p className="mb-3 text-xs text-muted">Fresh street: OOP acts first, both wagers zero, neither seat acted; the last full raise increment equals the minimum opening bet. Facing a wager: mark the bettor acted and enter its actual full-raise increment. Invalid histories fail rather than being repaired.</p>
          <div className="grid gap-3 sm:grid-cols-3">
            {field('oopWager', 'OOP current wager (bb)')}{field('ipWager', 'IP current wager (bb)')}
            <Select label="Actor" value={draft.actor} onChange={value => change('actor', value as '0' | '1')} options={[{ value: '0', label: 'OOP' }, { value: '1', label: 'IP' }]} />
            {field('lastFullRaise', 'Last full raise increment (bb)')}{field('raises', 'Raises already made')}
            <div>{(['oop', 'ip'] as const).map(p => <label key={p} className="flex min-h-11 items-center gap-2 text-sm"><input type="checkbox" checked={draft[`${p}Acted`]} onChange={e => change(`${p}Acted`, e.target.checked)} />{p.toUpperCase()} acted since full raise</label>)}</div>
          </div>
        </div>
        <div id="study-limits" hidden={panel !== 'limits'} className="space-y-2 border-y border-border py-2">
          <div className="grid gap-3 sm:grid-cols-2">
            <Select label="Solve quality · NashConv target" value={String(state.options.targetPotFraction)} onChange={value => study.edit({}, street, { targetPotFraction: Number(value) })} options={state.deep ? DEEP_QUALITY_PRESETS : STUDY_QUALITY_PRESETS} />
            <Select label="Explicit working-memory budget" value={String(state.options.memoryBudgetBytes)} onChange={value => study.edit({}, street, { memoryBudgetBytes: Number(value) })} options={[{ value: '268435456', label: '256 MiB' }, { value: '536870912', label: '512 MiB (default)' }, { value: '1073741824', label: '1 GiB' }, { value: '2147483648', label: '2 GiB · above the 2GB soft goal' }, { value: String(EXPANDED_STUDY_BUDGET), label: '4 GB · large trees' }]} />
          </div>
          <p className="text-xs text-muted">The target applies to both ranges and all legal future cards in the configured betting tree.</p>
        </div>
        <div id="study-details" hidden={panel !== 'details'} className="space-y-2 border-y border-border py-2">
          <p className="text-xs text-muted">Exact cards · complete configured game through river · rake-free · browser-local</p>
          {state.deep && <DeepSetupSummary metadata={state.deep.metadata} />}
          {street === 'flop' && <div className="space-y-2 text-xs text-muted">
            <div className="flex flex-wrap gap-2">
              <button type="button" className={button} onClick={() => study.edit(flopExample(), 'flop', { memoryBudgetBytes: 1073741824 }, 'original')}>Load 10bb-stack flop example · 1GiB budget</button>
              <button type="button" className={button} onClick={() => study.edit(fastFlopExample(), 'flop', { memoryBudgetBytes: 1073741824 }, 'raise')}>Load 13bb pot-raise example · 3 weighted combos per seat</button>
            </div>
            <p>Examples replace the board, ranges, pot, stacks and sizes and set a 1 GiB budget. Your accuracy target is kept.</p>
          </div>}
          <p className="text-xs text-muted">Classes or exact combos, e.g. AA,AKs,AsKh:0.5. Use “random” for all legal combos. Board blockers are removed explicitly; overlapping entries are rejected.</p>
          {game && plan && <p className="text-xs">Opening actions · {plan.rootActions.map(action => actionLabel(action, game.unitsPerBb, game)).join(' · ')} · estimated peak {(plan.estimatedPeakBytes / 1048576).toFixed(1)} MiB</p>}
          {game && <EffectiveMenus game={game} />}
        </div>
      </form>
    </div>
    {!preparing && <>
      <div className={statusHidden ? 'sr-only' : 'flex flex-wrap items-center gap-3'}>
        <p ref={statusRef} tabIndex={-1} role="status" aria-live="polite" aria-atomic="true" className="min-w-0 flex-1 text-sm focus:outline-none">{status}</p>
        {busy && <button className={button} onClick={() => { study.cancel(); setConfigOpen(true); }}>Cancel solve</button>}
      </div>
      {busy && overrun && <p role="status" className="text-sm text-muted">Solver is taking longer than usual. {state.phase === 'restoring' ? 'Checking the retained line under the qualified strategy.' : 'Solving continues at the requested quality.'} You can cancel at any time.</p>}
      {error && <div ref={errorRef} tabIndex={-1} role="alert" id="study-error" className="space-y-2 rounded border border-border bg-surface p-3 text-sm focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent"><p className="break-words">{error.message}</p><div className="flex flex-wrap gap-2">
        {error.field && <button type="button" className={button} onClick={() => focusField()}>Go to affected field</button>}
        {/^root:/.test(error.message) && <button type="button" className={button} onClick={() => focusField('lastFullRaise')}>Review current betting state</button>}
        {(error.scope === 'solve' || error.scope === 'line') && <button type="button" className={button} disabled={studyBusy(state) || error.scope === 'solve' && (previewPending || plan?.fits === false)} onClick={() => study.retry(plan?.gameKey)}>{error.scope === 'line' ? 'Retry line' : 'Retry solve'}</button>}
        <button type="button" className={button} onClick={() => setConfigOpen(true)}>Review configuration</button>
        </div><p className="text-xs text-muted">Your inputs and retained line are kept. Memory refusals require an explicit budget or tree adjustment; Retry never changes the requested quality or inputs.</p></div>}
      {notice && <p data-study-notice className="text-sm text-muted">{notice}</p>}
      {quality && <div className="flex flex-wrap items-center gap-x-4 gap-y-1 text-xs" data-river-quality>
        {view && <>
          {view.state.board.length === draft.board.length && <div className="flex gap-1" aria-label="Starting board">
            {draft.board.map(card => <PokerCard key={card} card={card} size="md" />)}
          </div>}
          {statusInToolbar && <span aria-hidden="true" className="font-medium">{status}</span>}
          <span className="tabular-nums">Pot {(view.state.potBeforeStreet + view.state.streetBets[0] + view.state.streetBets[1]) / 1000} BB · OOP {view.state.stacks[0] / 1000} · IP {view.state.stacks[1] / 1000}</span>
        </>}
        <details className="min-w-0 open:w-full">
          <summary className="cursor-pointer py-1.5 font-medium text-muted">
            {expandedChart ? 'Expanded-tree NashConv' : 'NashConv'} <span className="text-accent">{(quality.attainedPotFraction * 100).toFixed(3)}%</span>
          </summary>
          {state.deep && <DeepSetupSummary metadata={state.deep.metadata} />}
          <p>{menuLabel}{appliedExpansions.length > 0 && ` + ${addedSizeLabel}`} · target ≤{quality.requestedPotFraction * 100}% · rake-free · browser-local</p>
          {expandedChart && <p>Both best responses cover every weighted combo, legal runout and selected bet and raise in this expanded game. A further audit tests additional sizes.</p>}
          <p>Qualified for this configured {street === 'river' ? 'river' : `${street}-through-river`} game · NashConv {quality.nashConvBb.toFixed(5)} BB · target ≤{quality.requestedTargetBb.toFixed(5)} BB</p>
          <p>Response gains OOP / IP: {quality.responseGainBb.map(v => v.toFixed(5)).join(' / ')}bb. Exploitability = NashConv / 2: {quality.exploitabilityBb.toFixed(5)}bb per configured spot, not full-game bb/hand.</p>
          <p>{iterations.toLocaleString()} updates · {runtime?.clientElapsedMs === undefined ? 'Waiting for the first usable result frame' : `${(runtime.clientElapsedMs / 1000).toFixed(2)}s ${clientTiming}`} · {((runtime?.elapsedMs ?? 0) / 1000).toFixed(2)}s {workerTiming}. Projection {(snapshot!.estimatedPeakBytes / 1048576).toFixed(1)} MiB · peak allocator requests {((runtime?.allocatorPeakBytes ?? 0) / 1048576).toFixed(1)} MiB · WASM linear memory {((runtime?.wasmMemoryBytes ?? 0) / 1048576).toFixed(1)} MiB. Memory figures cover the solver allocations.</p>
          <p>EV = final stack minus supplied stack behind. Future actions follow this frozen average policy. Exact information-set responses; no neural leaves, rake or unrestricted-action guarantee. Root-weighted quality is not a pointwise bound on rare branches.</p>
          {runtime?.phases && <p>{state.reusedPolicyRuntime ? 'Original worker phases' : 'Worker phases'} · assets {(runtime.phases.assetInitializationMs/1000).toFixed(2)}s · preparation {(runtime.phases.preparationMs/1000).toFixed(2)}s · training {(runtime.phases.trainingMs/1000).toFixed(2)}s · freeze/profile/best-response checks {(runtime.phases.qualificationMs/1000).toFixed(2)}s · first view {(runtime.phases.firstViewMs/1000).toFixed(2)}s. Other delivery/yield overhead is included in the total.</p>}
          <p>{snapshot!.nodes.toLocaleString()} distinct history nodes · {snapshot!.geometryNodes.toLocaleString()} shared betting shapes · {snapshot!.boardContexts.toLocaleString()} ordered board contexts · {snapshot!.boardKernels.toLocaleString()} exact board-set kernels. Policies are not merged across histories.</p>
          <p className="break-all">Strategy {snapshot!.strategyKey} · game {snapshot!.gameKey} · {snapshot!.algorithm}</p>
        </details>
        <ExpandedTreeAudit compact state={state} disabled={studyBusy(state)}
          onRun={() => { setCardEdit(null); study.audit(); }}
          onRunAdaptive={study.canAuditAdaptively() ? () => {
            setCardEdit(null);
            if (study.audit(true)) statusRef.current?.focus({ preventScroll: true });
          } : undefined}
          onCancel={() => study.cancelAudit()} onApply={applyRecommendation} onChooseReference={chooseReference} />
        {appliedExpansions.length > 0 && <button type="button" className={button} disabled={studyBusy(state)} onClick={() => {
          setCardEdit(null);
          if (study.undoLastExpansion()) statusRef.current?.focus({ preventScroll: true });
        }}>{undoLabel}{!state.canReuseUndo && ' and solve'}</button>}
      </div>}
      {(snapshot || path.length > 0 || unapplied.length > 0) && <section aria-label="Postflop betting line" aria-busy={viewPending || busy} className="space-y-2 border-y border-border py-2">
        {(path.length > 0 || unapplied.length > 0) && <div className="flex flex-wrap items-center gap-2"><button className={button} disabled={!snapshot || viewPending || path.length === 0} onClick={() => navigate(path.slice(0, -1))}>Undo action</button><button className={button} disabled={studyBusy(state)} onClick={() => { setCardEdit(null); study.resetLine(); }}>Reset line</button>
          {view && <span className="text-xs text-muted">Reach {view.reachProbability > 0 && view.reachProbability < 0.00001 ? '<0.001' : (view.reachProbability * 100).toFixed(3)}%</span>}
        </div>}
        {view && view.state.board.length > draft.board.length && <div aria-label="Solved continuation board" className="flex flex-wrap gap-2">{view.state.board.map((card, index) => index < draft.board.length ? <PokerCard key={index} card={card} size="xl" /> : <button type="button" key={index} disabled={viewPending} className="rounded focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent" aria-label={`Change ${streetName(index+1).toLowerCase()} ${cardToStr(card)}`} aria-expanded={cardEdit === index} onClick={() => setCardEdit(cardEdit === index ? null : index)}><PokerCard card={card} size="xl" /></button>)}</div>}
        {cardEdit !== null && view && <fieldset className="space-y-2 rounded border border-border p-3"><legend className="text-sm">Replace {streetName(cardEdit+1).toLowerCase()} · later actions are retained where legal</legend><button type="button" className={button} onClick={() => setCardEdit(null)}>Close card choices</button><CardGrid used={new Set(view.state.board.filter((_,i) => i !== cardEdit))} onPick={card => { const eventIndex = path.map((id,i) => id.startsWith('card:') ? i : -1).filter(i => i >= 0)[cardEdit-draft.board.length]; study.replaceCard(eventIndex,card); setCardEdit(null); }} /></fieldset>}
        {!snapshot && <p className="text-xs text-muted">Retained line · awaiting a qualified solution for the edited inputs.</p>}
        <ol aria-label="Selected postflop actions" className="flex flex-wrap gap-2 empty:hidden">{[...path,...unapplied].map((id, index) => <li key={`${index}:${id}`}><button className={`${button} disabled:!opacity-100 ${index >= path.length ? 'border-dashed text-muted' : ''}`} onClick={() => navigate(path.slice(0, index))} disabled={!snapshot || viewPending || index >= path.length}>{index + 1}. {pathEventLabel([...path,...unapplied],index,draft.board.length)}{index >= path.length && ' · not applied'}</button></li>)}</ol>
        {view?.state.phase === 'chance' && <fieldset><legend className="mb-2 text-sm">Choose {streetName(view.state.board.length+1).toLowerCase()} · probabilities include both ranges and card removal</legend><div className="grid grid-cols-4 gap-2 sm:grid-cols-8">{view.chanceCards.map(({ card, probability }) => <button key={card} className={button} disabled={viewPending} onClick={() => { setCardEdit(null); study.chooseCard(card); }} aria-label={`${streetName(view.state.board.length+1)} ${cardToStr(card)}${probability === null ? ', zero-reach line' : `, ${(probability * 100).toFixed(2)} percent`}`}>{cardToStr(card)}<span className="block text-xs text-muted">{probability === null ? '—' : `${(probability * 100).toFixed(2)}%`}</span></button>)}</div></fieldset>}
        <div className="flex flex-wrap items-center gap-1.5">{actions.map(action => <button key={action.id} className="min-h-11 flex-[1_1_5rem] sm:flex-[1_1_7rem] rounded border border-border bg-surface px-2 py-1.5 text-left text-sm font-semibold focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent" style={{ borderTopColor: colors[label(action)], borderTopWidth: 3 } as CSSProperties} disabled={viewPending} onClick={() => { setCardEdit(null); study.act(action.id); }}>{label(action)}</button>)}
          {view?.state.phase === 'decision' && <button type="button" aria-label="Add a modeled size" aria-expanded={showSize} aria-controls="study-size-form" className={button} onClick={() => setShowSize(v => !v)}>+ Size</button>}
        </div>
        {view?.zeroReach && <p role="status" className="text-xs text-muted">Zero-reach line under the frozen policy. Frequencies remain inspectable; no posterior distribution or unavailable action EV is invented.</p>}
        {view?.terminalValueBb && <p className="text-sm">Terminal expected incremental EV: OOP {view.terminalValueBb[0].toFixed(4)}bb · IP {view.terminalValueBb[1].toFixed(4)}bb. The completed line remains available above.</p>}
        {view?.state.phase === 'decision' && <form id="study-size-form" hidden={!showSize} className="space-y-2" onSubmit={e => { e.preventDefault(); if (study.addSize(customSize)) { setCustomSize(''); setConfigOpen(true); } }}>
          <Field id="study-customSize" name={`Add ${view.state.toAct === 0 ? 'OOP' : 'IP'} ${Math.max(...view.state.streetBets) > view.state.streetBets[view.state.toAct!] ? 'raise' : 'bet'} size for this street`} value={customSize} invalid={error?.field === 'customSize'} onChange={setCustomSize} />
          <button type="submit" className={button} disabled={viewPending}>{menu === 'original' ? 'Add size to revised game' : 'Switch to Custom and add size'}</button><p className="text-xs text-muted">{menu !== 'original' && 'This edits your Custom sizes and switches away from the smaller menu. '}One size, e.g. 66% or 8bb. Percent raises use the pot after calling; bb sizes are street-local wager-to targets. This invalidates the old result and requires a fresh solve; an off-tree action has no frequency under the old policy. Effective caps and minimums still apply.</p>
        </form>}
      </section>}
      {display && view?.state.phase !== 'decision' && <p className="text-xs text-muted">Retained strategy: {display.title}. Combo blockers and values below refer to that decision’s board: {state.display!.state.board.map(cardToStr).join(' ')}.</p>}
      {!snapshot && game && !fromPreflop && !busy && <RangePreview game={game} />}
      {snapshot && <StrategyView decisionCheckSource={study.decisionSource(state)} decisionView={state.display ?? undefined}
        key={snapshot?.strategyKey ?? 'unfinished'} node={display ?? { title: 'Solve to inspect a qualified strategy', actions: [], rows: [] }} board={state.display?.state.board ?? draft.board} framed={false} compact matrixClassName="solver-workspace-matrix" pending={busy || !snapshot} completed={view?.state.phase !== 'decision'} />}
    </>}
  </section>;
}
