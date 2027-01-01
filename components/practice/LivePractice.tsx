'use client';

import Link from 'next/link';
import { ChevronDown } from 'lucide-react';
import { useEffect, useRef, useState, useSyncExternalStore, type FormEvent } from 'react';
import { CardSlots } from '@/components/board/CardPicker';
import { PokerCard } from '@/components/cards/PokerCard';
import { StudyPreflop } from '@/components/solver/StudyPreflop';
import { DeepSetupSummary } from '@/components/solver/DeepSetup';
import type { DeepSetupInput } from '@/lib/postflop/deep-setup-model';
import { LiveTrainer } from '@/components/solver/LiveTrainer';
import { Select } from '@/components/ui/Select';
import {
  LIVE_PRACTICE_EXAMPLES,
  LIVE_PRACTICE_MEMORY_BYTES,
  LIVE_PRACTICE_TARGET,
} from '@/lib/postflop/live-examples';
import { DEEP_QUALITY_PRESETS, STUDY_QUALITY_PRESETS } from '@/lib/postflop/quality';
import { PostflopStudy, studySolvePending } from '@/lib/postflop/session';
import { streetCards, type RiverDraft } from '@/lib/postflop/study';

const focus = 'focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent';
const control = `min-h-11 w-full min-w-0 rounded border border-border bg-bg px-3 py-2 text-sm text-fg ${focus}`;
const secondary = `study-button-secondary ${focus}`;
const primary = `study-button-primary ${focus} disabled:opacity-50`;
const solverLink = `font-medium text-accent underline underline-offset-4 ${focus}`;

type Example = (typeof LIVE_PRACTICE_EXAMPLES)[number];
const [defaultExample] = LIVE_PRACTICE_EXAMPLES;

function loadExample(study: PostflopStudy, example: Example, targetPotFraction = LIVE_PRACTICE_TARGET) {
  study.edit(example.draft(), example.street, {
    targetPotFraction,
    memoryBudgetBytes: LIVE_PRACTICE_MEMORY_BYTES,
  }, example.menu);
}

export function LivePractice({ initial }: { initial?: Pick<DeepSetupInput, 'depth' | 'line'> } = {}) {
  const [study] = useState(() => {
    const workspace = new PostflopStudy();
    loadExample(workspace, defaultExample);
    return workspace;
  });
  const state = useSyncExternalStore(study.subscribe, study.getSnapshot, study.getSnapshot);
  const { draft, street, options, error } = state;
  const busy = studySolvePending(state);
  const quality = state.phase === 'ready' && state.snapshot?.quality.qualified ? state.snapshot.quality : null;
  const [exampleId, setExampleId] = useState<Example['id'] | null>(defaultExample.id);
  const [customizing, setCustomizing] = useState(false);
  const solveRef = useRef<HTMLButtonElement>(null);
  const spotRef = useRef<HTMLHeadingElement>(null);
  const errorRef = useRef<HTMLDivElement>(null);
  const focusSetup = useRef<'spot' | 'solve' | null>(null);
  const qualified = quality !== null;

  useEffect(() => () => study.dispose(), [study]);
  useEffect(() => {
    if (!qualified && !busy && focusSetup.current) {
      const target = focusSetup.current === 'spot' ? spotRef : solveRef;
      focusSetup.current = null;
      target.current?.focus();
    }
  }, [busy, qualified]);
  useEffect(() => {
    if (!error) return;
    if (error.field) setCustomizing(true);
    errorRef.current?.focus();
  }, [error]);

  function changeSpot() {
    focusSetup.current = 'spot';
    study.edit({});
  }

  function selectExample(example: Example, reset = false) {
    setExampleId(example.id);
    loadExample(study, example, reset ? LIVE_PRACTICE_TARGET : options.targetPotFraction);
  }

  function change<K extends keyof RiverDraft>(key: K, value: RiverDraft[K]) {
    setExampleId(null);
    study.edit({ [key]: value });
  }

  function solve(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    study.solve();
  }

  function invalidField(field: keyof RiverDraft) {
    return {
      'aria-invalid': error?.field === field || undefined,
      'aria-describedby': error?.field === field ? 'live-practice-error' : undefined,
    };
  }

  if (qualified) {
    return <LiveTrainer key={state.snapshot?.strategyKey} study={study} state={state} onChangeSpot={changeSpot}
      initialHero={state.deep?.hero} decisionCheckSource={study.decisionSource(state)} />;
  }

  return (
    <form onSubmit={solve} className="mx-auto grid max-w-5xl gap-4" aria-labelledby="live-practice-setup">
      <div>
        <h2 id="live-practice-setup" ref={spotRef} tabIndex={-1} className={`text-xl font-semibold ${focus}`}>
          Choose a starting spot
        </h2>
        <p className="mt-1 text-sm text-muted">
          Solve the spot in your browser, then play against its strategy. Live hands stay in this session.
        </p>
      </div>
      <StudyPreflop study={study} state={state} initial={initial} onLoad={() => {
        setExampleId(null);
        setCustomizing(false);
      }} />
      {state.deep && <DeepSetupSummary metadata={state.deep.metadata} />}
      <div className="grid gap-3 lg:grid-cols-[minmax(0,1.2fr)_minmax(0,1fr)]">
        <fieldset disabled={busy} className="min-w-0 rounded-lg border border-border bg-surface p-4">
          <legend className="px-1 text-sm font-semibold">Example spots</legend>
          <div className="grid grid-cols-2 gap-2">
            {LIVE_PRACTICE_EXAMPLES.map(example => (
              <button
                key={example.id}
                type="button"
                aria-label={example.label}
                aria-describedby={`live-example-${example.id}`}
                aria-pressed={example.id === exampleId}
                onClick={() => selectExample(example)}
                className={`min-h-20 rounded-md border px-3 py-2 text-left hover:border-accent disabled:opacity-60 ${focus} ${
                  example.id === exampleId ? 'border-accent bg-accent/10' : 'border-border bg-bg'
                }`}
              >
                <span className="block text-sm font-semibold">{example.label}</span>
                <span id={`live-example-${example.id}`} className="block text-xs text-muted">{example.description}</span>
              </button>
            ))}
          </div>
        </fieldset>
        <section className="min-w-0 rounded-lg border border-border bg-surface p-4" aria-labelledby="live-practice-board">
          <h3 id="live-practice-board" className="mb-2 text-sm font-semibold">Starting board</h3>
          {customizing && !busy && !state.deep ? (
            <CardSlots
              count={streetCards[street]}
              cards={draft.board}
              used={new Set(draft.board)}
              onChange={cards => change('board', cards)}
              size="md"
            />
          ) : (
            <div className="flex flex-wrap gap-1.5">
              {Array.from({ length: streetCards[street] }, (_, index) => (
                <PokerCard key={index} card={draft.board[index]} size="md" />
              ))}
            </div>
          )}
          <dl className="mt-3 grid grid-cols-3 gap-2 text-xs">
            <div><dt className="text-muted">Starting pot</dt><dd className="font-semibold">{draft.pot || '—'} BB</dd></div>
            <div><dt className="text-muted">OOP stack</dt><dd className="font-semibold">{draft.oopStack || '—'} BB</dd></div>
            <div><dt className="text-muted">IP stack</dt><dd className="font-semibold">{draft.ipStack || '—'} BB</dd></div>
          </dl>
          {!state.deep && (
            <dl className="mt-3 grid gap-2 border-t border-border pt-3 text-xs">
              <div className="flex flex-wrap items-baseline gap-x-2"><dt className="text-muted">OOP range</dt><dd className="max-h-16 min-w-0 overflow-auto break-all font-mono">{draft.oopRange || '—'}</dd></div>
              <div className="flex flex-wrap items-baseline gap-x-2"><dt className="text-muted">IP range</dt><dd className="max-h-16 min-w-0 overflow-auto break-all font-mono">{draft.ipRange || '—'}</dd></div>
            </dl>
          )}
        </section>
      </div>
      <div className="rounded-lg border border-border bg-surface px-4 py-2">
        <button
          type="button"
          aria-expanded={customizing}
          aria-controls="live-practice-customize"
          disabled={busy}
          className={`flex min-h-11 w-full items-center justify-between gap-2 rounded text-left text-sm font-semibold disabled:opacity-60 ${focus}`}
          onClick={() => setCustomizing(!customizing)}
        >
          Customize spot
          <ChevronDown aria-hidden="true" className={`h-4 w-4 ${customizing ? 'rotate-180' : ''}`} />
        </button>
        <fieldset id="live-practice-customize" hidden={!customizing} disabled={busy} className="min-w-0 space-y-3 border-t border-border py-3">
          <p className="text-xs text-muted">{state.deep ? 'Apply the preflop setup again for a different flop. Editing a range, pot or stack turns the spot into a custom game.' : 'Select a board card above to replace it.'} Ranges accept hand classes and exact combos with optional weights, such as AA or AsKh:0.5.</p>
          <div className="grid gap-3 sm:grid-cols-2">
            <label className="grid min-w-0 gap-1 text-xs text-muted">
              OOP weighted range
              <textarea rows={2} className={`${control} font-mono`} spellCheck={false} value={draft.oopRange} {...invalidField('oopRange')} onChange={event => change('oopRange', event.target.value)} />
            </label>
            <label className="grid min-w-0 gap-1 text-xs text-muted">
              IP weighted range
              <textarea rows={2} className={`${control} font-mono`} spellCheck={false} value={draft.ipRange} {...invalidField('ipRange')} onChange={event => change('ipRange', event.target.value)} />
            </label>
          </div>
          <div className="grid gap-3 sm:grid-cols-3">
            {([
              ['pot', 'Starting pot (BB)'],
              ['oopStack', 'OOP stack behind (BB)'],
              ['ipStack', 'IP stack behind (BB)'],
            ] as const).map(([key, label]) => (
              <label key={key} className="grid min-w-0 gap-1 text-xs text-muted">
                {label}
                <input className={control} inputMode="decimal" value={draft[key]} {...invalidField(key)} onChange={event => change(key, event.target.value)} />
              </label>
            ))}
          </div>
          <div className="flex flex-wrap items-center gap-x-4 gap-y-2 text-sm">
            <button type="button" className={secondary} onClick={() => selectExample(defaultExample, true)}>Reset to default</button>
            <Link href="/solver" className={solverLink}>Open Solver for betting sizes and advanced settings</Link>
          </div>
        </fieldset>
      </div>

      <div className="flex flex-wrap items-end gap-3">
        <Select
          className="w-full sm:max-w-xs"
          label="Solve quality · NashConv target"
          options={state.deep ? DEEP_QUALITY_PRESETS : STUDY_QUALITY_PRESETS}
          disabled={busy}
          value={String(options.targetPotFraction)}
          onChange={value => study.edit({}, street, { targetPotFraction: Number(value) })}
        />
        <button ref={solveRef} type="submit" disabled={busy} className={primary}>
          {busy ? 'Solving…' : error?.scope === 'solve' ? 'Retry solve' : 'Solve spot'}
        </button>
        {busy && <button type="button" className={secondary} onClick={() => {
          focusSetup.current = 'solve';
          study.cancel();
        }}>Cancel solve</button>}
      </div>
      <p role="status" aria-atomic="true" className="text-sm text-muted empty:sr-only">
        {busy && state.overrun ? 'Solver is taking longer than usual. ' : ''}
        {busy ? state.status : state.phase === 'cancelled' ? 'Solve cancelled. Your spot is ready to try again.' : ''}
      </p>
      {error && (
        <div id="live-practice-error" ref={errorRef} tabIndex={-1} role="alert" className={`space-y-1 rounded border border-border bg-surface p-3 text-sm ${focus}`}>
          <p className="font-semibold">{error.scope === 'input' ? 'Check your spot inputs' : 'Solve stopped before qualification'}</p>
          <p className="break-words text-muted">{error.message}</p>
        </div>
      )}
    </form>
  );
}
