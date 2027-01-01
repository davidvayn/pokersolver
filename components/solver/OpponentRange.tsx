'use client';

import { useEffect, useRef } from 'react';
import type { DeepOpponentEvidence, DeepOpponentProfile } from '@/lib/preflop/adaptive-deep-model';
import { observedAction, type DeepSetupInput, type DeepSetupMetadata } from '@/lib/postflop/deep-setup-model';

type Seat = 0 | 1;
type Source = 'baseline' | 'observed' | 'history' | DeepOpponentProfile;
export interface OpponentForm {
  source: Source;
  taken: string;
  opportunities: string;
  history?: { name: string; rows: DeepOpponentEvidence[] };
  error?: string;
  pending?: boolean;
}
type Context = Pick<DeepSetupInput, 'line' | 'depth'> & { seat: Seat };

const sources: Record<Source, string> = {
  baseline: 'Weighted baseline',
  lag: 'Loose-aggressive (LAG)',
  loosePassive: 'Loose-passive',
  observed: 'Observed counts',
  history: 'Import opponent history',
};

export function opponentForm(adjustment?: DeepSetupMetadata['adjustment']): OpponentForm {
  const read = adjustment?.evidence;
  // On return from play, restore the counts for this specific decision only.
  if (read && 'taken' in read)
    return { source: 'observed', taken: String(read.taken), opportunities: String(read.opportunities) };
  return { source: read?.profile ?? 'baseline', taken: '', opportunities: '' };
}

function actionLabel({ line, seat }: Context) {
  const { decision, action } = observedAction(line, seat);
  switch (decision) {
    case 'open':
      return 'BTN opens';
    case 'vsOpen':
      return action === 'call' ? 'BB calls 2.5 BB' : 'BB 3-bets facing 2.5 BB';
    case 'vsThreeBet':
      return action === 'call' ? 'BTN calls 10 BB' : 'BTN 4-bets facing 10 BB';
    case 'vsFourBet':
      return action === 'call' ? 'BB calls 25 BB' : 'BB 5-bets facing 25 BB';
    case 'vsFiveBet':
      return 'BTN calls 60 BB';
  }
}

function observation({ depth, line, seat }: Context, form: OpponentForm): DeepOpponentEvidence {
  const { decision, action } = observedAction(line, seat);
  return (
    form.history?.rows.find((row) => row.depth === depth && row.decision === decision && row.action === action) ?? {
      depth,
      decision,
      action,
      taken: 0,
      opportunities: 0,
    }
  );
}

export function opponentInput(context: Context, form: OpponentForm): DeepSetupInput['opponent'] {
  const { seat } = context;
  const { source, taken, opportunities } = form;
  if (source === 'baseline') return;
  if (source === 'history') {
    if (!form.history) throw new Error('Choose a completed hand history for one opponent.');
    return { seat, evidence: observation(context, form) };
  }
  if (source === 'observed') {
    if (!/^\d+$/.test(taken) || !/^\d+$/.test(opportunities)) throw new Error('Enter both counts as whole numbers.');
    return {
      seat,
      evidence: {
        depth: context.depth,
        ...observedAction(context.line, seat),
        taken: Number(taken),
        opportunities: Number(opportunities),
      },
    };
  }
  return { seat, evidence: { profile: source } };
}

interface Props extends Context {
  inline?: boolean;
  form: OpponentForm;
  change: (value: OpponentForm) => void;
  control: string;
  field: string;
}

export function OpponentRange({ form, change, control, field, inline, ...context }: Props) {
  const worker = useRef<Worker | null>(null);
  useEffect(() => () => worker.current?.terminate(), []);
  const history = observation(context, form);
  function readFile(file: File) {
    worker.current?.terminate();
    const base = { ...opponentForm(), source: 'history' } as const;
    try {
      const reader = (worker.current = new Worker(new URL('../../lib/preflop/opponent-worker.ts', import.meta.url), {
        type: 'module',
      }));
      change({ ...base, pending: true });
      const finish = (result: Partial<OpponentForm>) => {
        reader.terminate();
        if (worker.current !== reader) return;
        worker.current = null;
        change({ ...base, ...result });
      };
      reader.onmessage = ({ data }) =>
        finish(data.error ? { error: data.error } : { history: { name: file.name, rows: data.rows } });
      reader.onerror = (e) => {
        e.preventDefault();
        finish({ error: 'Could not process this history.' });
      };
      reader.postMessage(file);
    } catch {
      worker.current?.terminate();
      change({ ...base, error: 'Could not open this history.' });
    }
  }
  return (
    <div className={inline ? 'contents' : 'grid min-w-0 gap-1.5 text-xs text-muted'}>
      <label className={inline ? `${field} col-span-2 lg:col-span-1` : field}>
        Opponent range
        <select
          className={control}
          value={form.source}
          onChange={(event) => {
            worker.current?.terminate();
            worker.current = null;
            change({ ...opponentForm(), source: event.target.value as Source });
          }}
        >
          {Object.entries(sources).map(([key, label]) => (
            <option key={key} value={key}>
              {label}
            </option>
          ))}
        </select>
      </label>
      {form.source !== 'baseline' && (
        <div className="col-span-full grid min-w-0 items-center gap-x-4 gap-y-1 text-xs text-muted lg:grid-cols-[auto_1fr]">
          <p className="font-semibold text-fg">
            {actionLabel(context)} · {context.depth} BB
          </p>
          {form.source === 'observed' && (
            <div className="grid grid-cols-2 gap-3">
              <label className={field}>
                Times taken
                <input
                  className={control}
                  inputMode="numeric"
                  value={form.taken}
                  onChange={(event) => change({ ...form, taken: event.target.value })}
                />
              </label>
              <label className={field}>
                Opportunities
                <input
                  className={control}
                  inputMode="numeric"
                  value={form.opportunities}
                  onChange={(event) => change({ ...form, opportunities: event.target.value })}
                />
              </label>
            </div>
          )}
          {form.source === 'history' && (
            <>
              <label className="flex min-w-0 flex-wrap items-center gap-2">
                <span className="sr-only">Completed hands for one opponent</span>
                <span className="cursor-pointer rounded border border-border px-3 py-2 font-medium text-fg has-[:focus-visible]:ring-2 has-[:focus-visible]:ring-accent">
                  {form.history ? 'Replace history' : 'Choose history'}
                  <input
                    aria-label="Completed hands for one opponent"
                    className="sr-only"
                    type="file"
                    accept=".json,application/json"
                    onChange={(event) => {
                      const file = event.target.files?.[0];
                      if (file) readFile(file);
                      event.target.value = '';
                    }}
                  />
                </span>
                {form.history && <span className="min-w-0 break-all">{form.history.name}</span>}
              </label>
              <p>
                Choose a local JSON array of public hand histories or completed Slumbot hands (200 BB). Each file replaces
                the previous opponent.
              </p>
              {form.pending && <p role="status">Counting actions…</p>}
              {form.error && (
                <p role="alert" className="text-fg">
                  {form.error}
                </p>
              )}
              {form.history && (
                <p role="status" className="break-words text-fg">
                  {history.taken} of {history.opportunities} matching opportunities
                </p>
              )}
            </>
          )}
          {form.source === 'observed' || form.source === 'history' ? (
            <p>
              One opponent, 50+ opportunities. The 95% lower bound must clear baseline by 3 points. Maximum increase 10
              points.
            </p>
          ) : (
            <p>
              Assumed increase for this action only.{' '}
              {form.source === 'lag'
                ? 'Add 10 percentage points for raises or 5 for calls.'
                : 'Add 10 percentage points for calls or 5 for opens. Re-raises stay at baseline.'}
            </p>
          )}
        </div>
      )}
    </div>
  );
}

export function AppliedOpponent({ metadata }: { metadata: DeepSetupMetadata }) {
  const adjustment = metadata.adjustment;
  if (!adjustment) return <p>Both seats use the weighted baseline.</p>;
  const { evidence, seat, baselineRate, appliedRate, reason, evidenceLowerBound } = adjustment;
  const percent = (rate: number) => (100 * rate).toFixed(1) + '%';
  return (
    <>
      <p>
        {actionLabel({ ...metadata, seat })} ·{' '}
        {'profile' in evidence ? sources[evidence.profile] : `${evidence.taken} of ${evidence.opportunities} observed`}
        {evidenceLowerBound !== null && ` · 95% lower bound ${percent(evidenceLowerBound)}`}
      </p>
      <p>
        Baseline {percent(baselineRate)} · Applied {percent(appliedRate)}. {reason}
      </p>
    </>
  );
}
