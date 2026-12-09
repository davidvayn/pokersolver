'use client';

import { useEffect, useMemo, useRef, useState, useSyncExternalStore, type CSSProperties, type FormEvent } from 'react';
import { CardGrid, CardSlots } from '@/components/board/CardPicker';
import { PokerCard } from '@/components/cards/PokerCard';
import { cardToStr } from '@/lib/cards';
import { StrategyView, colorForActions } from '@/components/solver/SolverResults';
import { Select } from '@/components/ui/Select';
import { PostflopStudy, studyBusy } from '@/lib/postflop/session';
import { STUDY_QUALITY_PRESETS } from '@/lib/postflop/quality';
import { actionLabel, flopExample, pathEventLabel, riverStrategy, streetCards, streetName, type RiverDraft, type StudyStreet } from '@/lib/postflop/study';

const control = 'min-h-11 w-full min-w-0 rounded border border-border bg-surface px-3 py-2 text-sm text-fg focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent';
const button = 'min-h-11 rounded border border-border px-3 text-sm focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent disabled:opacity-40';
function Field({ name, value, onChange, id, invalid }: { name: string; value: string; onChange: (value: string) => void; id: string; invalid?: boolean }) {
  return <label className="grid min-w-0 gap-1 text-xs text-muted">{name}<input id={id} className={control} value={value} aria-invalid={invalid || undefined} aria-describedby={invalid ? 'study-error' : undefined} onChange={e => onChange(e.target.value)} /></label>;
}
export function RiverWorkspace() {
  const [study] = useState(() => new PostflopStudy());
  const state = useSyncExternalStore(study.subscribe, study.getSnapshot, study.getSnapshot);
  const { draft, street, snapshot, view, path, unapplied, runtime, iterations, overrun, status, error, notice } = state;
  const busy = state.phase === 'solving';
  const viewPending = state.phase === 'navigating' || state.phase === 'restoring';
  const display = useMemo(() => state.display ? riverStrategy(state.display) : null, [state.display]);
  const [configOpen, setConfigOpen] = useState(true);
  const [customSize, setCustomSize] = useState('');
  const [cardEdit, setCardEdit] = useState<number | null>(null);
  const statusRef = useRef<HTMLParagraphElement>(null);
  const errorRef = useRef<HTMLDivElement>(null);
  useEffect(() => () => study.dispose(), [study]);
  useEffect(() => { if (!snapshot) setCardEdit(null); }, [snapshot]);
  useEffect(() => {
    if (!snapshot) return;
    setConfigOpen(false);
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
    e.preventDefault(); setCardEdit(null); study.solve();
  }
  function navigate(next: string[]) { setCardEdit(null); study.navigate(next); }
  function focusField(key = error?.field) {
    if (!key) return;
    if (key !== 'customSize') setConfigOpen(true);
    requestAnimationFrame(() => { const el = document.getElementById(`study-${key}`); const details = el?.closest('details'); if (details) details.open = true; el?.focus(); });
  }
  const actions = view?.actions ?? [];
  const label = (action: (typeof actions)[number]) => actionLabel(action, 1000, view?.state);
  const colors = colorForActions(actions.map(label));
  const quality = snapshot?.quality;
  return <section data-solver-workspace data-river-workspace className="solver-workspace solver-study-workspace min-w-0 space-y-4 text-fg">
    <div className="flex flex-wrap items-center justify-between gap-3">
      <div><h1 className="text-lg font-semibold">Postflop study</h1><p className="text-xs text-muted">Exact cards · complete configured game through river · rake-free · browser-local</p></div>
      <button className={button} aria-expanded={configOpen} aria-controls="river-configuration" onClick={() => setConfigOpen(v => !v)}>Configure game</button>
    </div>
    <div id="study-board" tabIndex={-1} className="solver-settings focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent"><div className="solver-board"><CardSlots label="Starting board" count={streetCards[street]} cards={draft.board} used={new Set(draft.board)} onChange={cards => change('board', cards)} size="xl" /></div></div>
    <form id="river-configuration" hidden={!configOpen} onSubmit={solve} className="space-y-4 rounded-lg border border-border bg-surface p-4">
      <Select label="Starting street" value={street} onChange={value => { study.setStreet(value as StudyStreet); setCardEdit(null); }} options={[{ value: 'river', label: 'River only' }, { value: 'turn', label: 'Turn through river (joint solve)' }, { value:'flop',label:'Flop through river (joint solve)' }]} />
      {street === 'flop' && <div className="space-y-2 text-xs text-muted"><p>Complete flop trees can exceed the budget or take longer than ten seconds. No ranges or actions are silently removed.</p><button type="button" className={button} onClick={() => study.edit(flopExample(), 'flop', { memoryBudgetBytes: 1073741824 })}>Load 10bb-stack flop example · 1GiB budget</button><p>The example replaces ranges, board, pot, stacks and sizing grids. Your accuracy target is kept.</p></div>}
      <div className="grid gap-4 sm:grid-cols-2">
        {(['oop', 'ip'] as const).map(p => <label key={p} className="grid min-w-0 gap-1 text-xs text-muted">{p.toUpperCase()} weighted range<textarea id={`study-${p}Range`} className={`${control} min-h-24 font-mono`} value={draft[`${p}Range`]} aria-invalid={error?.field === `${p}Range` || undefined} aria-describedby={error?.field === `${p}Range` ? 'study-error' : undefined} onChange={e => change(`${p}Range`, e.target.value)} spellCheck={false} /></label>)}
      </div>
      <p className="text-xs text-muted">Classes or exact combos, e.g. AA,AKs,AsKh:0.5. Use “random” for all legal combos. Board blockers are removed explicitly; overlapping entries are rejected.</p>
      <div className="grid gap-3 sm:grid-cols-3">
        {field('pot', 'Pot before current wagers (bb)')}
        {field('oopStack', 'OOP stack behind (bb)')}
        {field('ipStack', 'IP stack behind (bb)')}
      </div>
      {street === 'flop' && <fieldset className="grid gap-3 sm:grid-cols-2"><legend className="mb-2 text-sm font-medium">Flop sizes</legend>
        {(['flopOopBet','flopIpBet','flopOopRaise','flopIpRaise'] as const).map(key => field(key, `Flop ${key.startsWith('flopOop')?'OOP':'IP'} ${key.endsWith('Bet')?'bets':'raises'}`))}
      </fieldset>}
      {street !== 'river' && <fieldset className="grid gap-3 sm:grid-cols-2"><legend className="mb-2 text-sm font-medium">Turn sizes</legend>
        {(['turnOopBet', 'turnIpBet', 'turnOopRaise', 'turnIpRaise'] as const).map(key => field(key, `Turn ${key.startsWith('turnOop') ? 'OOP' : 'IP'} ${key.endsWith('Bet') ? 'bets' : 'raises'}`))}
      </fieldset>}
      <fieldset className="grid gap-3 sm:grid-cols-2"><legend className="mb-2 text-sm font-medium">River sizes</legend>
        {(['oopBet', 'ipBet', 'oopRaise', 'ipRaise'] as const).map(key => field(key, `River ${key.startsWith('oop') ? 'OOP' : 'IP'} ${key.endsWith('Bet') ? 'bets' : 'raises'}`))}
      </fieldset>
      <p className="text-xs text-muted">Up to three regular sizes per grid, e.g. 33%,75%,125% or 8bb. Fixed sizes are street-local wager-to targets; pot raises use the pot after calling.</p>
      <div className="grid gap-3 sm:grid-cols-3">{field('minBet', 'Minimum opening bet (bb)')}{field('maxRaises', 'Maximum raises after opening bet')}<label className="flex min-h-11 items-center gap-2 text-sm"><input type="checkbox" checked={draft.allIn} onChange={e => change('allIn', e.target.checked)} />Include effective all-in</label></div>
      <p className="text-xs text-muted">Leave the raise limit blank for no configured limit. Empty size grids allow check/call/fold and the optional all-in; minimum-raise and effective-stack rules still apply.</p>
      <details className="rounded border border-border p-3"><summary className="min-h-11 cursor-pointer text-sm">Current betting state (advanced)</summary>
        <p className="mb-3 text-xs text-muted">Fresh street: OOP acts first, both wagers zero, neither seat acted; the last full raise increment equals the minimum opening bet. Facing a wager: mark the bettor acted and enter its actual full-raise increment. Invalid histories fail rather than being repaired.</p>
        <div className="grid gap-3 sm:grid-cols-3">
          {field('oopWager', 'OOP current wager (bb)')}{field('ipWager', 'IP current wager (bb)')}
          <Select label="Actor" value={draft.actor} onChange={value => change('actor', value as '0' | '1')} options={[{ value: '0', label: 'OOP' }, { value: '1', label: 'IP' }]} />
          {field('lastFullRaise', 'Last full raise increment (bb)')}{field('raises', 'Raises already made')}
          <div>{(['oop', 'ip'] as const).map(p => <label key={p} className="flex min-h-11 items-center gap-2 text-sm"><input type="checkbox" checked={draft[`${p}Acted`]} onChange={e => change(`${p}Acted`, e.target.checked)} />{p.toUpperCase()} acted since full raise</label>)}</div>
        </div>
      </details>
      <div className="grid gap-3 sm:grid-cols-2">
        <Select label="Solve quality · NashConv target" value={String(state.options.targetPotFraction)} onChange={value => study.edit({}, street, { targetPotFraction: Number(value) })} options={STUDY_QUALITY_PRESETS} />
        <Select label="Explicit working-memory budget" value={String(state.options.memoryBudgetBytes)} onChange={value => study.edit({}, street, { memoryBudgetBytes: Number(value) })} options={[{ value: '268435456', label: '256 MiB' }, { value: '536870912', label: '512 MiB (default)' }, { value: '1073741824', label: '1 GiB' }, { value: '2147483648', label: '2 GiB · above the 2GB soft goal' }]} />
      </div>
      <p className="text-xs text-muted">Quick study stops at a looser measured NashConv (2% of the starting pot) to reduce waiting. Standard keeps the original 0.5% target. Both solve the same complete game; lower targets take longer. The attained error is shown with the result, not a claim about full-hand exploitability.</p>
      <p className="text-xs text-muted">Precision 0.001bb. All legal future cards and configured actions are solved together. Large trees may exceed the budget; nothing is silently pruned. No trained depth, neural model or database is used by this study.</p>
      <button type="submit" className={`${button} bg-accent text-accent-fg`} disabled={studyBusy(state)}>Solve {street === 'flop' ? 'flop + turn + river' : street === 'turn' ? 'turn + river' : 'river'} game</button>
    </form>
    <div className="flex flex-wrap items-center gap-3">
      <p ref={statusRef} tabIndex={-1} role="status" aria-live="polite" aria-atomic="true" className="min-w-0 flex-1 text-sm focus:outline-none">{status}</p>
      {busy && <button className={button} onClick={() => study.cancel()}>Cancel solve</button>}
    </div>
    {busy && overrun && <p role="status" className="text-sm text-muted">Solver is taking longer than usual. Solving continues at the requested quality; you can cancel at any time.</p>}
    {error && <div ref={errorRef} tabIndex={-1} role="alert" id="study-error" className="space-y-2 rounded border border-border bg-surface p-3 text-sm focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent"><p className="break-words">{error.message}</p><div className="flex flex-wrap gap-2">
      {error.field && <button type="button" className={button} onClick={() => focusField()}>Go to affected field</button>}
      {/^root:/.test(error.message) && <button type="button" className={button} onClick={() => focusField('lastFullRaise')}>Review current betting state</button>}
      {(error.scope === 'solve' || error.scope === 'line') && <button type="button" className={button} disabled={studyBusy(state)} onClick={() => study.retry()}>{error.scope === 'line' ? 'Retry line' : 'Retry solve'}</button>}
      <button type="button" className={button} onClick={() => setConfigOpen(true)}>Review configuration</button>
      </div><p className="text-xs text-muted">Your inputs and retained line are kept. Memory refusals require an explicit budget or tree adjustment; Retry never changes the requested quality or inputs.</p></div>}
    {notice && <p data-study-notice className="text-sm text-muted">{notice}</p>}
    {quality && <div className="space-y-2 rounded-lg border border-border bg-surface p-3 text-xs" data-river-quality>
      <p className="font-semibold">Qualified for this configured {street === 'river' ? 'river' : `${street}-through-river`} game · NashConv {quality.nashConvBb.toFixed(5)}bb ({(quality.attainedPotFraction * 100).toFixed(3)}% of starting pot), target ≤{quality.requestedTargetBb.toFixed(5)}bb</p>
      <details><summary className="min-h-11 cursor-pointer">Quality, runtime and assumptions</summary>
        <p>Response gains OOP / IP: {quality.responseGainBb.map(v => v.toFixed(5)).join(' / ')}bb. Exploitability = NashConv / 2: {quality.exploitabilityBb.toFixed(5)}bb per configured spot, not full-game bb/hand.</p>
        <p>{iterations.toLocaleString()} updates · {runtime?.clientElapsedMs === undefined ? 'Waiting for the first usable result frame' : `${(runtime.clientElapsedMs / 1000).toFixed(2)}s form submission to first usable result frame`}; {((runtime?.elapsedMs ?? 0) / 1000).toFixed(2)}s inside worker including asset initialization, preparation, training, qualification and first view. Projection {(snapshot!.estimatedPeakBytes / 1048576).toFixed(1)} MiB; peak allocator requests {((runtime?.allocatorPeakBytes ?? 0) / 1048576).toFixed(1)} MiB; WASM linear memory {((runtime?.wasmMemoryBytes ?? 0) / 1048576).toFixed(1)} MiB. These exclude whole-browser/JS memory; this single run is not p90 qualification.</p>
        <p>EV = final stack minus supplied stack behind. Future actions follow this frozen average policy. Exact information-set responses; no neural leaves, rake or unrestricted-action guarantee. Root-weighted quality is not a pointwise bound on rare branches.</p>
        {runtime?.phases && <p>Worker phases: assets {(runtime.phases.assetInitializationMs/1000).toFixed(2)}s · preparation {(runtime.phases.preparationMs/1000).toFixed(2)}s · training {(runtime.phases.trainingMs/1000).toFixed(2)}s · freeze/profile/best-response checks {(runtime.phases.qualificationMs/1000).toFixed(2)}s · first view {(runtime.phases.firstViewMs/1000).toFixed(2)}s. Other delivery/yield overhead is included in the total.</p>}
        <p>{snapshot!.nodes.toLocaleString()} distinct history nodes · {snapshot!.geometryNodes.toLocaleString()} shared betting shapes · {snapshot!.boardContexts.toLocaleString()} ordered board contexts · {snapshot!.boardKernels.toLocaleString()} exact board-set kernels. Policies are not merged across histories.</p>
        <p className="break-all">Strategy {snapshot!.strategyKey} · game {snapshot!.gameKey} · {snapshot!.algorithm}</p>
      </details>
    </div>}
    {(snapshot || path.length > 0 || unapplied.length > 0) && <section aria-label="Postflop betting line" aria-busy={viewPending || busy} className="space-y-3 border-y border-border py-3">
      <div className="flex flex-wrap items-center gap-2"><button className={button} disabled={!snapshot || viewPending || path.length === 0} onClick={() => navigate(path.slice(0, -1))}>Undo action</button><button className={button} disabled={studyBusy(state)} onClick={() => { setCardEdit(null); study.resetLine(); }}>Reset line</button>
        {view && <span className="ml-auto text-xs tabular-nums">Pot {((view.state.potBeforeStreet + view.state.streetBets[0] + view.state.streetBets[1]) / 1000).toFixed(3)}bb · OOP {(view.state.stacks[0] / 1000).toFixed(3)}bb · IP {(view.state.stacks[1] / 1000).toFixed(3)}bb</span>}
      </div>
      {view && <p className="text-sm">Current board: {view.state.board.map(cardToStr).join(' ')} · line reach {view.reachProbability > 0 && view.reachProbability < 0.00001 ? '<0.001' : (view.reachProbability * 100).toFixed(3)}%</p>}
      {view && view.state.board.length > draft.board.length && <div aria-label="Solved continuation board" className="flex flex-wrap gap-2">{view.state.board.map((card, index) => index < draft.board.length ? <PokerCard key={index} card={card} size="xl" /> : <button type="button" key={index} disabled={viewPending} className="rounded focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent" aria-label={`Change ${streetName(index+1).toLowerCase()} ${cardToStr(card)}`} aria-expanded={cardEdit === index} onClick={() => setCardEdit(cardEdit === index ? null : index)}><PokerCard card={card} size="xl" /></button>)}</div>}
      {cardEdit !== null && view && <fieldset className="space-y-2 rounded border border-border p-3"><legend className="text-sm">Replace {streetName(cardEdit+1).toLowerCase()} · later actions are retained where legal</legend><button type="button" className={button} onClick={() => setCardEdit(null)}>Close card choices</button><CardGrid used={new Set(view.state.board.filter((_,i) => i !== cardEdit))} onPick={card => { const eventIndex = path.map((id,i) => id.startsWith('card:') ? i : -1).filter(i => i >= 0)[cardEdit-draft.board.length]; study.replaceCard(eventIndex,card); setCardEdit(null); }} /></fieldset>}
      {!snapshot && <p className="text-xs text-muted">Retained line · awaiting a qualified solution for the edited inputs.</p>}
      <ol aria-label="Selected postflop actions" className="flex flex-wrap gap-2">{[...path,...unapplied].map((id, index) => <li key={`${index}:${id}`}><button className={`${button} disabled:!opacity-100 ${index >= path.length ? 'border-dashed text-muted' : ''}`} onClick={() => navigate(path.slice(0, index))} disabled={!snapshot || viewPending || index >= path.length}>{index + 1}. {pathEventLabel([...path,...unapplied],index,draft.board.length)}{index >= path.length && ' · not applied'}</button></li>)}</ol>
      {view?.state.phase === 'chance' && <fieldset><legend className="mb-2 text-sm">Choose {streetName(view.state.board.length+1).toLowerCase()} · probabilities include both ranges and card removal</legend><div className="grid grid-cols-4 gap-2 sm:grid-cols-8">{view.chanceCards.map(({ card, probability }) => <button key={card} className={button} disabled={viewPending} onClick={() => { setCardEdit(null); study.chooseCard(card); }} aria-label={`${streetName(view.state.board.length+1)} ${cardToStr(card)}${probability === null ? ', zero-reach line' : `, ${(probability * 100).toFixed(2)} percent`}`}>{cardToStr(card)}<span className="block text-xs text-muted">{probability === null ? '—' : `${(probability * 100).toFixed(2)}%`}</span></button>)}</div></fieldset>}
      <div className="grid gap-2 sm:grid-cols-3 lg:grid-cols-5">{actions.map(action => <button key={action.id} className="min-h-14 rounded border border-border bg-surface px-3 py-2 text-left text-sm font-semibold focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent" style={{ borderTopColor: colors[label(action)], borderTopWidth: 3 } as CSSProperties} disabled={viewPending} onClick={() => { setCardEdit(null); study.act(action.id); }}>{label(action)}</button>)}</div>
      {view?.zeroReach && <p role="status" className="text-xs text-muted">Zero-reach line under the frozen policy. Frequencies remain inspectable; no posterior distribution or unavailable action EV is invented.</p>}
      {view?.terminalValueBb && <p className="text-sm">Terminal expected incremental EV: OOP {view.terminalValueBb[0].toFixed(4)}bb · IP {view.terminalValueBb[1].toFixed(4)}bb. The completed line remains available above.</p>}
      {view?.state.phase === 'decision' && <details className="rounded border border-border p-3"><summary className="min-h-11 cursor-pointer text-sm">Add a modeled size · requires a new solve</summary><form className="space-y-2" onSubmit={e => { e.preventDefault(); if (study.addSize(customSize)) { setCustomSize(''); setConfigOpen(true); } }}>
        <Field id="study-customSize" name={`Add ${view.state.toAct === 0 ? 'OOP' : 'IP'} ${Math.max(...view.state.streetBets) > view.state.streetBets[view.state.toAct!] ? 'raise' : 'bet'} size for this street`} value={customSize} invalid={error?.field === 'customSize'} onChange={setCustomSize} />
        <button type="submit" className={button} disabled={viewPending}>Add size to revised game</button><p className="text-xs text-muted">One size, e.g. 66% or 8bb. Percent raises use the pot after calling; bb sizes are street-local wager-to targets. This invalidates the old result and requires a fresh solve; an off-tree action has no frequency under the old policy. Effective caps and minimums still apply.</p>
      </form></details>}
    </section>}
    {display && view?.state.phase !== 'decision' && <p className="text-xs text-muted">Retained strategy: {display.title}. Combo blockers and values below refer to that decision’s board: {state.display!.state.board.map(cardToStr).join(' ')}.</p>}
    <StrategyView key={snapshot?.strategyKey ?? 'unfinished'} node={display ?? { title: 'Solve to inspect a qualified strategy', actions: [], rows: [] }} board={state.display?.state.board ?? draft.board} framed={false} compact matrixClassName="solver-workspace-matrix" pending={busy || !snapshot} completed={view?.state.phase !== 'decision'} />
  </section>;
}
