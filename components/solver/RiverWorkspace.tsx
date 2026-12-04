'use client';

import { useEffect, useRef, useState, type CSSProperties, type FormEvent } from 'react';
import { CardSlots } from '@/components/board/CardPicker';
import { PokerCard } from '@/components/cards/PokerCard';
import { cardToStr } from '@/lib/cards';
import { StrategyView, colorForActions } from '@/components/solver/SolverResults';
import { Select } from '@/components/ui/Select';
import { RiverClient, type RiverUpdate } from '@/lib/postflop/client';
import { actionLabel, flopExample, initialRiverDraft, pathEventLabel, riverGame, riverStrategy, streetCards, streetName, type RiverDraft, type StudyStreet } from '@/lib/postflop/study';
import type { RiverRuntime, RiverSnapshot, RiverView } from '@/lib/postflop/types';
import type { NodeStrategy } from '@/lib/solver/client';

const control = 'min-h-11 w-full min-w-0 rounded border border-border bg-surface px-3 py-2 text-sm text-fg focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent';
const button = 'min-h-11 rounded border border-border px-3 text-sm focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent disabled:opacity-40';
function Field({ name, value, onChange }: { name: string; value: string; onChange: (value: string) => void }) {
  return <label className="grid min-w-0 gap-1 text-xs text-muted">{name}<input className={control} value={value} onChange={e => onChange(e.target.value)} /></label>;
}
export function RiverWorkspace() {
  const client = useRef<RiverClient | null>(null);
  const [draft, setDraft] = useState<RiverDraft>(initialRiverDraft);
  const [street, setStreet] = useState<StudyStreet>('river');
  const [snapshot, setSnapshot] = useState<RiverSnapshot | null>(null);
  const [view, setView] = useState<RiverView | null>(null);
  const [display, setDisplay] = useState<NodeStrategy | null>(null);
  const [path, setPath] = useState<string[]>([]);
  const savedPath = useRef<string[]>([]);
  const [runtime, setRuntime] = useState<RiverRuntime | null>(null);
  const [iterations, setIterations] = useState(0);
  const [busy, setBusy] = useState(false);
  const [viewPending, setViewPending] = useState(false);
  const [overrun, setOverrun] = useState(false);
  const [status, setStatus] = useState('Configure a postflop game, then solve');
  const [error, setError] = useState('');
  const [configOpen, setConfigOpen] = useState(true);
  const [target, setTarget] = useState('0.005');
  const [budget, setBudget] = useState('536870912');
  const statusRef = useRef<HTMLParagraphElement>(null);
  const solveStarted = useRef(0);
  useEffect(() => { const c = new RiverClient(); client.current = c; return () => { c.dispose(); client.current = null; }; }, []);
  useEffect(() => {
    if (!snapshot) return;
    const frame = requestAnimationFrame(() => setRuntime(r => r ? { ...r, clientElapsedMs: performance.now() - solveStarted.current } : r));
    return () => cancelAnimationFrame(frame);
  }, [snapshot]);
  function invalidate() {
    client.current?.cancel(); setSnapshot(null); setView(null); setDisplay(null); setBusy(false); setViewPending(false); setOverrun(false); setError(''); setStatus('Inputs changed · solve the revised game');
  }
  function change<K extends keyof RiverDraft>(key: K, value: RiverDraft[K]) { invalidate(); if (key === 'board') setConfigOpen(true); setDraft(d => ({ ...d, [key]: value })); }
  function show(next: RiverView) {
    setView(next); setPath(next.path); savedPath.current = next.path; setViewPending(false);
    if (next.state.phase === 'decision') setDisplay(riverStrategy(next));
    setStatus(next.state.phase === 'fold' ? `${next.state.winner === 0 ? 'OOP' : 'IP'} wins by fold` : next.state.phase === 'showdown' ? 'Showdown · conditional range values, not a private-hand winner' : next.state.phase === 'chance' ? `Choose the ${streetName(next.state.board.length+1).toLowerCase()} · all continuations already solved` : `${streetName(next.state.board.length)} · ${next.state.toAct === 0 ? 'OOP' : 'IP'} to act`);
  }
  function update(event: RiverUpdate) {
    if (event.kind === 'starting') { setBusy(true); setStatus('Starting local WebAssembly solver…'); }
    else if (event.kind === 'overrun') setOverrun(true);
    else if (event.kind === 'cancelled') { setBusy(false); setStatus('Solve cancelled · computation released'); }
    else if (event.kind === 'error') {
      setError(event.requestId !== undefined ? `The retained line is unavailable in this game: ${event.message}. Reset line to return to the root.` : event.message);
      setStatus(event.requestId !== undefined ? 'Line unavailable · reset to the frozen root' : 'Solver stopped · no qualified strategy available');
      setViewPending(false); if (event.requestId === undefined) { setBusy(false); setSnapshot(null); setView(null); setDisplay(null); }
    } else if (event.kind === 'progress') {
      setIterations(event.iterations); setRuntime(event.runtime);
      setStatus(`Solving · ${event.iterations.toLocaleString()} updates${event.snapshot ? ` · NashConv ${event.snapshot.quality.nashConvBb.toFixed(4)}bb / target ${event.snapshot.quality.requestedTargetBb.toFixed(4)}bb` : event.iterations === 0 ? ' · preparing complete tree' : ' · training joint policy'}`);
    } else if (event.kind === 'complete') {
      const retained = savedPath.current;
      setBusy(false); setSnapshot(event.snapshot); setRuntime(event.runtime); setIterations(event.snapshot.iterations); setConfigOpen(false); show(event.view);
      if (retained.length) { setViewPending(true); client.current?.view(retained); }
    } else if (event.kind === 'view') { show(event.view); statusRef.current?.focus({ preventScroll: true }); }
  }
  function solve(e: FormEvent) {
    e.preventDefault();
    solveStarted.current = performance.now();
    try {
      if (draft.board.length !== streetCards[street]) throw new Error(`Select ${streetCards[street]} ${street} board cards`);
      const game = riverGame(draft);
      const retained = [...path]; invalidate(); savedPath.current = retained; setIterations(0); setRuntime(null);
      client.current?.start(game, { targetPotFraction: Number(target), memoryBudgetBytes: Number(budget) }, update);
    } catch (reason) { setError(String(reason)); }
  }
  function navigate(next: string[]) { setError(''); setViewPending(true); client.current?.view(next); }
  const actions = view?.actions ?? [];
  const label = (action: (typeof actions)[number]) => actionLabel(action, 1000, view?.state);
  const colors = colorForActions(actions.map(label));
  const quality = snapshot?.quality;
  return <section data-solver-workspace data-river-workspace className="solver-workspace solver-study-workspace min-w-0 space-y-4 text-fg">
    <div className="flex flex-wrap items-center justify-between gap-3">
      <div><h1 className="text-lg font-semibold">Postflop study</h1><p className="text-xs text-muted">Exact cards · complete configured game through river · rake-free · browser-local</p></div>
      <button className={button} aria-expanded={configOpen} aria-controls="river-configuration" onClick={() => setConfigOpen(v => !v)}>Configure game</button>
    </div>
    <div className="solver-settings"><div className="solver-board"><CardSlots count={streetCards[street]} cards={draft.board} used={new Set(draft.board)} onChange={cards => change('board', cards)} size="xl" /></div></div>
    <form id="river-configuration" hidden={!configOpen} onSubmit={solve} className="space-y-4 rounded-lg border border-border bg-surface p-4">
      <Select label="Starting street" value={street} onChange={value => { invalidate(); setStreet(value as StudyStreet); setDraft(d => ({ ...d, board: d.board.slice(0,streetCards[value as StudyStreet]) })); }} options={[{ value: 'river', label: 'River only' }, { value: 'turn', label: 'Turn through river (joint solve)' }, { value:'flop',label:'Flop through river (joint solve)' }]} />
      {street === 'flop' && <div className="space-y-2 text-xs text-muted"><p>Complete flop trees can exceed the budget or take longer than ten seconds. No ranges or actions are silently removed.</p><button type="button" className={button} onClick={() => { invalidate(); setDraft(flopExample()); setBudget('1073741824'); }}>Load 10bb-stack flop example · 1GiB budget</button><p>The example replaces ranges, board, pot, stacks and sizing grids. Your accuracy target is kept.</p></div>}
      <div className="grid gap-4 sm:grid-cols-2">
        {(['oop', 'ip'] as const).map(p => <label key={p} className="grid min-w-0 gap-1 text-xs text-muted">{p.toUpperCase()} weighted range<textarea className={`${control} min-h-24 font-mono`} value={draft[`${p}Range`]} onChange={e => change(`${p}Range`, e.target.value)} spellCheck={false} /></label>)}
      </div>
      <p className="text-xs text-muted">Classes or exact combos, e.g. AA,AKs,AsKh:0.5. Use “random” for all legal combos. Board blockers are removed explicitly; overlapping entries are rejected.</p>
      <div className="grid gap-3 sm:grid-cols-3">
        <Field name="Pot before current wagers (bb)" value={draft.pot} onChange={v => change('pot', v)} />
        <Field name="OOP stack behind (bb)" value={draft.oopStack} onChange={v => change('oopStack', v)} />
        <Field name="IP stack behind (bb)" value={draft.ipStack} onChange={v => change('ipStack', v)} />
      </div>
      {street === 'flop' && <fieldset className="grid gap-3 sm:grid-cols-2"><legend className="mb-2 text-sm font-medium">Flop sizes</legend>
        {(['flopOopBet','flopIpBet','flopOopRaise','flopIpRaise'] as const).map(key => <Field key={key} name={`Flop ${key.startsWith('flopOop')?'OOP':'IP'} ${key.endsWith('Bet')?'bets':'raises'}`} value={draft[key]} onChange={v=>change(key,v)} />)}
      </fieldset>}
      {street !== 'river' && <fieldset className="grid gap-3 sm:grid-cols-2"><legend className="mb-2 text-sm font-medium">Turn sizes</legend>
        {(['turnOopBet', 'turnIpBet', 'turnOopRaise', 'turnIpRaise'] as const).map(key => <Field key={key} name={`Turn ${key.startsWith('turnOop') ? 'OOP' : 'IP'} ${key.endsWith('Bet') ? 'bets' : 'raises'}`} value={draft[key]} onChange={v => change(key, v)} />)}
      </fieldset>}
      <fieldset className="grid gap-3 sm:grid-cols-2"><legend className="mb-2 text-sm font-medium">River sizes</legend>
        {(['oopBet', 'ipBet', 'oopRaise', 'ipRaise'] as const).map(key => <Field key={key} name={`${key.startsWith('oop') ? 'OOP' : 'IP'} ${key.endsWith('Bet') ? 'bets' : 'raises'}`} value={draft[key]} onChange={v => change(key, v)} />)}
      </fieldset>
      <p className="text-xs text-muted">Up to three regular sizes per grid, e.g. 33%,75%,125% or 8bb. Fixed sizes are street-local wager-to targets; pot raises use the pot after calling.</p>
      <div className="grid gap-3 sm:grid-cols-2"><Field name="Maximum raises after opening bet" value={draft.maxRaises} onChange={v => change('maxRaises', v)} /><label className="flex min-h-11 items-center gap-2 text-sm"><input type="checkbox" checked={draft.allIn} onChange={e => change('allIn', e.target.checked)} />Include effective all-in</label></div>
      <details className="rounded border border-border p-3"><summary className="min-h-11 cursor-pointer text-sm">Current betting state (advanced)</summary>
        <p className="mb-3 text-xs text-muted">Fresh street: OOP acts first, both wagers zero, neither seat acted. Facing a wager: mark the bettor acted. Invalid histories fail rather than being repaired.</p>
        <div className="grid gap-3 sm:grid-cols-3">
          <Field name="OOP current wager (bb)" value={draft.oopWager} onChange={v => change('oopWager', v)} /><Field name="IP current wager (bb)" value={draft.ipWager} onChange={v => change('ipWager', v)} />
          <Select label="Actor" value={draft.actor} onChange={value => change('actor', value as '0' | '1')} options={[{ value: '0', label: 'OOP' }, { value: '1', label: 'IP' }]} />
          <Field name="Last full raise increment (bb)" value={draft.lastFullRaise} onChange={v => change('lastFullRaise', v)} /><Field name="Raises already made" value={draft.raises} onChange={v => change('raises', v)} />
          <div>{(['oop', 'ip'] as const).map(p => <label key={p} className="flex min-h-11 items-center gap-2 text-sm"><input type="checkbox" checked={draft[`${p}Acted`]} onChange={e => change(`${p}Acted`, e.target.checked)} />{p.toUpperCase()} acted since full raise</label>)}</div>
        </div>
      </details>
      <div className="grid gap-3 sm:grid-cols-2">
        <Select label="NashConv target" value={target} onChange={value => { invalidate(); setTarget(value); }} options={[{ value: '0.005', label: '0.5% of starting pot' }, { value: '0.001', label: '0.1% of starting pot' }, { value: '0.0001', label: '0.01% of starting pot' }]} />
        <Select label="Explicit working-memory budget" value={budget} onChange={value => { invalidate(); setBudget(value); }} options={[{ value: '268435456', label: '256 MiB' }, { value: '536870912', label: '512 MiB (default)' }, { value: '1073741824', label: '1 GiB' }, { value: '2147483648', label: '2 GiB · above the 2GB soft goal' }]} />
      </div>
      <p className="text-xs text-muted">1bb minimum opening bet; precision 0.001bb. All legal future cards and configured actions are solved together. Large trees may exceed the budget; nothing is silently pruned.</p>
      <button type="submit" className={`${button} bg-accent text-accent-fg`} disabled={busy}>Solve {street === 'flop' ? 'flop + turn + river' : street === 'turn' ? 'turn + river' : 'river'} game</button>
    </form>
    <div className="flex flex-wrap items-center gap-3">
      <p ref={statusRef} tabIndex={-1} role="status" aria-live="polite" aria-atomic="true" className="min-w-0 flex-1 text-sm focus:outline-none">{status}</p>
      {busy && <button className={button} onClick={() => client.current?.cancel()}>Cancel solve</button>}
    </div>
    {busy && overrun && <p role="status" className="text-sm text-muted">Solver is taking longer than usual. Solving continues at the requested quality; you can cancel at any time.</p>}
    {error && <p role="alert" className="rounded border border-border bg-surface p-3 text-sm">{error}</p>}
    {!snapshot && path.length > 0 && <p className="text-xs text-muted">Retained line: {path.join(' → ')}. It will be checked against the revised game after solving.</p>}
    {quality && <div className="space-y-2 rounded-lg border border-border bg-surface p-3 text-xs" data-river-quality>
      <p className="font-semibold">Qualified for this configured {street === 'river' ? 'river' : `${street}-through-river`} game · NashConv {quality.nashConvBb.toFixed(5)}bb ({(quality.attainedPotFraction * 100).toFixed(3)}% of starting pot), target ≤{quality.requestedTargetBb.toFixed(5)}bb</p>
      <details><summary className="min-h-11 cursor-pointer">Quality, runtime and assumptions</summary>
        <p>Response gains OOP / IP: {quality.responseGainBb.map(v => v.toFixed(5)).join(' / ')}bb. Exploitability = NashConv / 2: {quality.exploitabilityBb.toFixed(5)}bb per configured spot, not full-game bb/hand.</p>
        <p>{iterations.toLocaleString()} updates · {((runtime?.clientElapsedMs ?? runtime?.elapsedMs ?? 0) / 1000).toFixed(2)}s form submission to first result frame; {((runtime?.elapsedMs ?? 0) / 1000).toFixed(2)}s inside worker including asset initialization, preparation, training, qualification and first view. Projection {(snapshot!.estimatedPeakBytes / 1048576).toFixed(1)} MiB; peak allocator requests {((runtime?.allocatorPeakBytes ?? 0) / 1048576).toFixed(1)} MiB; WASM linear memory {((runtime?.wasmMemoryBytes ?? 0) / 1048576).toFixed(1)} MiB. These exclude whole-browser/JS memory; this single run is not p90 qualification.</p>
        <p>EV = final stack minus supplied stack behind. Future actions follow this frozen average policy. Exact information-set responses; no neural leaves, rake or unrestricted-action guarantee. Root-weighted quality is not a pointwise bound on rare branches.</p>
        {runtime?.phases && <p>Worker phases: assets {(runtime.phases.assetInitializationMs/1000).toFixed(2)}s · preparation {(runtime.phases.preparationMs/1000).toFixed(2)}s · training {(runtime.phases.trainingMs/1000).toFixed(2)}s · freeze/profile/best-response checks {(runtime.phases.qualificationMs/1000).toFixed(2)}s · first view {(runtime.phases.firstViewMs/1000).toFixed(2)}s. Other delivery/yield overhead is included in the total.</p>}
        <p>{snapshot!.nodes.toLocaleString()} distinct history nodes · {snapshot!.geometryNodes.toLocaleString()} shared betting shapes · {snapshot!.boardContexts.toLocaleString()} ordered board contexts · {snapshot!.boardKernels.toLocaleString()} exact board-set kernels. Policies are not merged across histories.</p>
        <p className="break-all">Strategy {snapshot!.strategyKey} · game {snapshot!.gameKey} · {snapshot!.algorithm}</p>
      </details>
    </div>}
    {snapshot && view && <section aria-label="Frozen postflop betting line" aria-busy={viewPending} className="space-y-3 border-y border-border py-3">
      <div className="flex flex-wrap items-center gap-2"><button className={button} disabled={viewPending || path.length === 0} onClick={() => navigate(path.slice(0, -1))}>Undo action</button><button className={button} disabled={viewPending} onClick={() => navigate([])}>Reset line</button>
        <span className="ml-auto text-xs tabular-nums">Pot {((view.state.potBeforeStreet + view.state.streetBets[0] + view.state.streetBets[1]) / 1000).toFixed(3)}bb · OOP {(view.state.stacks[0] / 1000).toFixed(3)}bb · IP {(view.state.stacks[1] / 1000).toFixed(3)}bb</span>
      </div>
      <p className="text-sm">Current board: {view.state.board.map(cardToStr).join(' ')} · line reach {(view.reachProbability * 100).toFixed(3)}%</p>
      {view.state.board.length > draft.board.length && <div aria-label="Solved continuation board" className="flex gap-2">{view.state.board.map(card => <PokerCard key={card} card={card} size="xl" />)}</div>}
      <ol aria-label="Selected postflop actions" className="flex flex-wrap gap-2">{path.map((id, index) => <li key={`${index}:${id}`}><button className={button} onClick={() => navigate(path.slice(0, index))} disabled={viewPending}>{index + 1}. {pathEventLabel(path,index,draft.board.length)}</button></li>)}</ol>
      {view.state.phase === 'chance' && <fieldset><legend className="mb-2 text-sm">Choose {streetName(view.state.board.length+1).toLowerCase()} · probabilities include both ranges and card removal</legend><div className="grid grid-cols-4 gap-2 sm:grid-cols-8">{view.chanceCards.map(({ card, probability }) => <button key={card} className={button} disabled={viewPending} onClick={() => navigate([...path, `card:${card}`])} aria-label={`${streetName(view.state.board.length+1)} ${cardToStr(card)}${probability === null ? ', zero-reach line' : `, ${(probability * 100).toFixed(2)} percent`}`}>{cardToStr(card)}<span className="block text-xs text-muted">{probability === null ? '—' : `${(probability * 100).toFixed(2)}%`}</span></button>)}</div></fieldset>}
      <div className="grid gap-2 sm:grid-cols-3 lg:grid-cols-5">{actions.map(action => <button key={action.id} className="min-h-14 rounded border border-border bg-surface px-3 py-2 text-left text-sm font-semibold focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent" style={{ borderTopColor: colors[label(action)], borderTopWidth: 3 } as CSSProperties} disabled={viewPending} onClick={() => navigate([...path, action.id])}>{label(action)}</button>)}</div>
      {view.zeroReach && <p role="status" className="text-xs text-muted">Zero-reach line under the frozen policy. Frequencies remain inspectable; no posterior distribution or unavailable action EV is invented.</p>}
      {view.terminalValueBb && <p className="text-sm">Terminal expected incremental EV: OOP {view.terminalValueBb[0].toFixed(4)}bb · IP {view.terminalValueBb[1].toFixed(4)}bb. The completed line remains available above.</p>}
    </section>}
    <StrategyView key={snapshot?.strategyKey ?? 'unfinished'} node={display ?? { title: 'Solve to inspect a qualified strategy', actions: [], rows: [] }} board={view?.state.board ?? draft.board} framed={false} compact matrixClassName="solver-workspace-matrix" pending={busy || !snapshot} completed={view?.state.phase !== 'decision'} />
  </section>;
}
