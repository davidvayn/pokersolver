'use client';

import { useEffect, useId, useRef, useState } from 'react';
import { cardToStr } from '@/lib/cards';
import { DECISION_EV_TOLERANCE_BB, DECISION_FREQUENCY_TOLERANCE, type DecisionCheck as CheckResult, type DecisionCheckReason } from '@/lib/postflop/decision-check';
import { DecisionCheckClient, type DecisionCheckInput, type DecisionCheckUpdate } from '@/lib/postflop/decision-client';
import { MAX_COMBINED_MEMORY_BYTES, usesExtendedDecisionReplay } from '@/lib/postflop/decision-worker-core';
import { cardsForCombo } from '@/lib/postflop/live-ranges';
import { actionLabel } from '@/lib/postflop/study';
import type { CoreAction, RiverView } from '@/lib/postflop/types';

export type DecisionCheckSource = Pick<DecisionCheckInput, 'game' | 'snapshot' | 'options' | 'retainedMemoryBytes' | 'computeThreads'>;

type Props = {
  source: DecisionCheckSource;
  path: string[];
  actor: 0 | 1;
  comboKey: number;
  actions: CoreAction[];
  chosenActionId?: string;
  baselineView?: RiverView;
};

const button = 'study-button-secondary focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent';
const number = 'font-mono tabular-nums';
const reasonLabels: Record<DecisionCheckReason, string> = {
  'insufficient-checkpoints': 'Too few qualified checkpoints for comparison.',
  'missing-combo': 'The selected combo is missing from a checkpoint.',
  'missing-action-ev': 'At least one modeled action has no conditional EV.',
  'zero-reach': 'This public line has zero modeled reach at a checkpoint.',
  'zero-combo-reach': 'This combo has zero modeled reach at a checkpoint.',
  'rare-path': 'This line is rare even after accounting for the observed board cards.',
  'action-ev-drift': 'At least one action EV moved beyond the check tolerance.',
  'frequency-drift': 'At least one action frequency moved beyond the check tolerance.',
  'local-regret': 'The modeled gain over the strategy mix exceeds the check tolerance.',
};
const resultLabels: Record<CheckResult['status'], string> = {
  'within-tolerance': 'Within check tolerances',
  'outside-tolerance': 'Outside check tolerances',
  unverified: 'Decision check inconclusive',
};

function measure(value: number | null | undefined, unit: string, digits: number) {
  if (value == null) return 'Unavailable';
  if (value > 0 && value < 10 ** -digits) return `<${(10 ** -digits).toFixed(digits)}${unit}`;
  if (value < 0 && value > -(10 ** -digits)) return `≈${(0).toFixed(digits)}${unit}`;
  return `${value.toFixed(digits).replace('-', '−')}${unit}`;
}

const bb = (value: number | null | undefined) => measure(value, ' bb', 3);
const percent = (value: number | null | undefined, digits = 2) => measure(value == null ? value : value * 100, '%', digits);
const points = (value: number | null | undefined) => measure(value == null ? value : value * 100, ' pp', 2);

function SummaryStat({ label, value }: { label: string; value: string }) {
  return <div className="min-w-0 rounded border border-border p-2">
    <dt className="text-muted">{label}</dt>
    <dd className={`mt-1 font-semibold ${number}`}>{value}</dd>
  </div>;
}

function Change({ value }: { value: string }) {
  return <span className="block text-muted"><span className="sr-only">Largest change </span><span aria-hidden="true">Δ </span>{value}</span>;
}

function playedGap(result: CheckResult, index: number, chosenActionId: string): number | null {
  const evs = result.actions.map(row => row.values[index]?.evBb);
  const selected = result.actions.find(row => row.actionId === chosenActionId)?.values[index]?.evBb;
  if (selected == null || evs.some(ev => ev == null)) return null;
  return evs.reduce<number>((best, ev) => Math.max(best, ev ?? best), selected) - selected;
}

export function DecisionCheckResults({ result, labels, chosenActionId }: {
  result: CheckResult;
  labels: Record<string, string>;
  chosenActionId?: string;
}) {
  const last = result.checkpoints.length - 1;
  return <div className="space-y-2">
    {result.reasons.length > 0 && <ul className="list-disc space-y-1 pl-4 text-muted">
      {result.reasons.map(reason => <li key={reason}>{reasonLabels[reason]}</li>)}
    </ul>}
    <dl className="grid grid-cols-2 gap-2 sm:grid-cols-3">
      <SummaryStat label="Largest action EV drift" value={bb(result.maxActionEvDriftBb)} />
      <SummaryStat label="Largest frequency drift" value={points(result.maxFrequencyDrift)} />
      <SummaryStat label="Largest gain over the mix" value={bb(result.maxLocalRegretBb)} />
    </dl>
    {!!result.actions.length && <table className="w-full text-left">
      <caption className="py-1 text-left text-muted">{last > 0 ? 'Original → latest qualified checkpoint · Δ largest change' : 'Original qualified checkpoint'}</caption>
      <thead className="text-muted">
        <tr className="border-b border-border">
          <th scope="col" className="py-1.5 pr-2 font-medium">Action</th>
          <th scope="col" className="px-1 py-1.5 text-right font-medium">EV</th>
          <th scope="col" className="py-1.5 pl-1 text-right font-medium">Frequency</th>
        </tr>
      </thead>
      <tbody className="divide-y divide-border">
        {result.actions.map(({ actionId, values, evDriftBb, frequencyDrift }) => <tr key={actionId}>
          <th scope="row" className="py-1.5 pr-2 font-medium">
            {labels[actionId] ?? actionId}{actionId === chosenActionId && <span className="block text-accent">You played</span>}
          </th>
          <td className={`px-1 py-1.5 text-right ${number}`}>
            {bb(values[0]?.evBb)}{last > 0 && <span className="block">→ {bb(values[last]?.evBb)}</span>}
            {evDriftBb !== null && <Change value={bb(evDriftBb)} />}
          </td>
          <td className={`py-1.5 pl-1 text-right ${number}`}>
            {percent(values[0]?.probability)}{last > 0 && <span className="block">→ {percent(values[last]?.probability)}</span>}
            {frequencyDrift !== null && <Change value={points(frequencyDrift)} />}
          </td>
        </tr>)}
      </tbody>
    </table>}
    {last > 0 && chosenActionId && <p>
      EV gap for your choice <strong className={number}>{bb(playedGap(result, 0, chosenActionId))} → {bb(playedGap(result, last, chosenActionId))}</strong>
    </p>}
    {last >= 0 && <details className="border-t border-border">
      <summary className="min-h-11 cursor-pointer py-3 font-medium focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent">Checkpoint details</summary>
      <ul className="divide-y divide-border">
        {result.checkpoints.map((checkpoint, index) => <li key={checkpoint.strategyKey} className="space-y-1 py-2">
          <p className="font-medium">{index === 0 ? 'Original · ' : ''}{checkpoint.iterations.toLocaleString('en-US')} updates</p>
          <p className="text-muted">
            NashConv {bb(checkpoint.nashConvBb)} · line reach {percent(checkpoint.reachProbability, 4)} · combo share {percent(checkpoint.comboWeight, 4)}
          </p>
          <p className="text-muted">Chance-adjusted line reach {percent(checkpoint.chanceAdjustedReach, 4)}</p>
          <p className="text-muted">Gain over the mix {bb(checkpoint.localRegretBb)}</p>
        </li>)}
      </ul>
    </details>}
    <p className="text-muted">The check allows up to {DECISION_EV_TOLERANCE_BB} bb of EV drift and gain over the mix, and up to {DECISION_FREQUENCY_TOLERANCE * 100} percentage points of frequency drift. The gain over the mix is the best modeled action EV minus the combo’s strategy-weighted EV.</p>
  </div>;
}

/** Remount on a different public decision, combo, policy or budget. */
export function DecisionCheck(props: Props) {
  const { source, path, actor, comboKey, chosenActionId } = props;
  const key = JSON.stringify([source.snapshot.gameKey, source.snapshot.strategyKey, path, actor, comboKey, chosenActionId,
    source.options.targetPotFraction, source.options.memoryBudgetBytes, source.retainedMemoryBytes, source.computeThreads]);
  return <DecisionCheckPanel key={key} {...props} />;
}

function DecisionCheckPanel({ source, path, actor, comboKey, actions, chosenActionId, baselineView }: Props) {
  const titleId = useId();
  const descriptionId = useId();
  const [event, setEvent] = useState<DecisionCheckUpdate | null>(null);
  const client = useRef<DecisionCheckClient | null>(null);
  const active = useRef<symbol | null>(null);
  const extended = usesExtendedDecisionReplay(source.game);
  const combinedBytes = source.retainedMemoryBytes + source.snapshot.estimatedPeakBytes;
  const needsApproval = extended && combinedBytes > source.options.memoryBudgetBytes;
  useEffect(() => () => {
    active.current = null;
    client.current?.cancel();
  }, []);

  if (combinedBytes > MAX_COMBINED_MEMORY_BYTES) {
    return <p className="mt-3 text-xs text-muted" data-decision-check>
      This decision needs more than 4 GB to replay alongside the frozen study. Local convergence is unverified.
    </p>;
  }

  function start() {
    if (active.current) return;
    client.current ??= new DecisionCheckClient();
    const request = Symbol();
    active.current = request;
    setEvent({ kind: 'starting' });
    try {
      client.current.start({ ...source, path, actor, comboKey, baselineView, allowExtendedMemory: needsApproval ? true : undefined }, update => {
        if (active.current !== request) return;
        if (update.kind !== 'starting' && update.kind !== 'progress') active.current = null;
        setEvent(update);
      });
    } catch (error) {
      active.current = null;
      client.current.cancel();
      setEvent({ kind: 'unavailable', reason: error instanceof Error ? error.message : 'The check could not start.' });
    }
  }

  function cancel() {
    active.current = null;
    client.current?.cancel();
    setEvent({ kind: 'cancelled' });
  }

  const pending = event?.kind === 'starting' || event?.kind === 'progress';
  const status = event?.kind === 'starting' ? 'Preparing the decision check…'
    : event?.kind === 'progress' ? `Checking convergence · ${event.iterations.toLocaleString('en-US')} of up to ${event.maximumIterations.toLocaleString('en-US')} updates`
    : event?.kind === 'complete' ? resultLabels[event.result.status]
    : event?.kind === 'unavailable' ? `Decision check unavailable. ${event.reason}`
    : event?.kind === 'cancelled' ? 'Decision check cancelled.' : '';
  const labels = Object.fromEntries(actions.map(action => [action.id, actionLabel(action, source.game.unitsPerBb, baselineView?.state)]));

  return <section data-decision-check aria-labelledby={titleId} className="mt-3 space-y-2 border-t border-border pt-3 text-xs">
    <h3 id={titleId} className="text-sm font-semibold">Decision check · {cardsForCombo(comboKey).map(cardToStr).join(' ')}</h3>
    <p id={descriptionId} className="text-muted">Compare this combo’s action EVs and frequencies with additional solver updates.
      {!needsApproval && ' The check runs on your device within the study’s memory budget.'}
      {extended && ' This check can take up to five minutes.'}
      {needsApproval && ' Approve up to 4 GB of combined working memory on your device for the replay and the frozen study.'}
    </p>
    <button type="button" className={button} onClick={pending ? cancel : start} aria-describedby={descriptionId}>
      {pending ? 'Cancel decision check' : needsApproval ? 'Allow 4 GB and check convergence' : event ? 'Rerun decision check' : 'Check decision convergence'}
    </button>
    <p role="status" aria-atomic="true" className={status ? 'break-words font-medium' : 'sr-only'}>{status}</p>
    {event?.kind === 'complete' && <DecisionCheckResults result={event.result} labels={labels} chosenActionId={chosenActionId} />}
  </section>;
}

export function SolverComboDecisionCheck({ source, view, comboKey }: { source: DecisionCheckSource; view: RiverView; comboKey: number }) {
  const actor = view.state.toAct;
  if (view.state.phase !== 'decision' || actor === null || view.zeroReach ||
      source.snapshot.strategyKey !== view.strategyKey || source.snapshot.gameKey !== view.gameKey ||
      !view.rows.some(row => row.comboKey === comboKey && row.posteriorWeight > 0)) return null;
  return <DecisionCheck source={source} path={view.path} actor={actor} comboKey={comboKey} actions={view.actions} baselineView={view} />;
}
