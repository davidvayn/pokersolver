'use client';

import { useId, useMemo, useState } from 'react';
import { ChevronLeft, ChevronRight } from 'lucide-react';
import { cardToStr } from '@/lib/cards';
import { SUIT_COLORS, SUIT_NAMES, SUIT_SYMBOLS } from '@/lib/combo-breakdown';
import { cardsForCombo } from '@/lib/postflop/live-ranges';
import type { LiveFrame, LiveSeat } from '@/lib/postflop/live-types';
import { actionLabel, streetName } from '@/lib/postflop/study';
import { DecisionCheck, type DecisionCheckSource } from './DecisionCheck';

const panel = 'min-w-0 rounded-lg border border-border bg-surface p-3 sm:p-4';
const focusRing = 'focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent';
const field = `min-h-10 w-full min-w-0 rounded border border-border bg-bg px-2.5 text-sm text-fg ${focusRing}`;
const pageSize = 8;

function percent(value: number, digits = 1): string {
  const percentage = value * 100;
  const minimum = 10 ** -digits;
  if (percentage > 0 && percentage < minimum) return `<${minimum}%`;
  if (percentage < 100 && percentage > 100 - minimum) return `>${100 - minimum}%`;
  return `${percentage.toLocaleString('en-US', { maximumFractionDigits: digits })}%`;
}

function evLabel(value: number | null, signed = true): string {
  if (value === null) return 'Unavailable';
  if (value === 0) return '0.00 bb';
  const sign = value < 0 ? '−' : signed ? '+' : '';
  const magnitude = Math.abs(value);
  if (magnitude < 0.0001) return signed ? '≈0.00 bb' : '<0.0001 bb';
  return `${sign}${magnitude.toFixed(magnitude < 0.01 ? 4 : 2)} bb`;
}

export function LastDecision({ frame }: { frame: LiveFrame }) {
  const last = frame.feedback.at(-1);
  if (!last) return null;
  const choice = last.actions.find(row => row.action.id === last.choice);
  return <a href="#live-review" className={`mt-3 flex min-h-11 flex-wrap items-center justify-between gap-1 border-t border-border pt-2 text-xs text-muted lg:hidden ${focusRing}`}>
    <span>Last EV <strong className="text-fg">{evLabel(choice?.evBb ?? null)}</strong> · Gap <strong className="text-fg">{evLabel(last.lossBb, false)}</strong></span>
    <span className="font-semibold text-accent">Review decision ↓</span>
  </a>;
}

function CardNames({ cards }: { cards: readonly number[] }) {
  const label = cards.map(card => `${cardToStr(card)[0]} of ${SUIT_NAMES[card & 3].toLowerCase()}`).join(', ');
  return <span role="img" aria-label={label} className="inline-flex flex-wrap gap-1 font-mono text-xs font-semibold">
    {cards.map(card => <span key={card} aria-hidden="true"
      className={`rounded-sm bg-surface-2 px-1 py-0.5 ${SUIT_COLORS[card & 3].text}`}>
      {cardToStr(card)[0]}{SUIT_SYMBOLS[card & 3]}
    </span>)}
  </span>;
}

function DecisionReview({ frame, unitsPerBb, decisionCheckSource }: {
  frame: LiveFrame;
  unitsPerBb: number;
  decisionCheckSource?: DecisionCheckSource;
}) {
  const { feedback, hero, heroKey } = frame;
  const titleId = useId();
  const [selection, setSelection] = useState<{ index: number; count: number } | null>(null);
  const index = selection?.count === feedback.length ? selection.index : feedback.length - 1;
  const decision = feedback[index];
  const chosen = decision?.actions.find(row => row.action.id === decision.choice);
  const best = decision?.bestEvBb == null ? undefined : decision.actions.find(row => row.evBb === decision.bestEvBb);

  return <section className={panel} aria-labelledby={titleId}>
    <h2 id={titleId} className="text-sm font-semibold">Decision review</h2>
    {!decision ? <p className="mt-2 text-sm text-muted" role="status">
      Your EV and the solver’s action mix will appear after you act.
    </p> : <>
      {feedback.length > 1 && <label className="mt-3 grid gap-1 text-xs text-muted">
        Review a decision
        <select className={field} value={index}
          onChange={event => setSelection({ count: feedback.length, index: Number(event.target.value) })}>
          {feedback.map((entry, i) => {
            const played = entry.actions.find(row => row.action.id === entry.choice);
            return <option key={i} value={i}>
              {i + 1}. {streetName(entry.board.length)} · {played ? actionLabel(played.action, unitsPerBb) : 'Decision'}
              {i === feedback.length - 1 ? ' (latest)' : ''}
            </option>;
          }).reverse()}
        </select>
      </label>}
      <div className="mt-3 flex flex-wrap items-center justify-between gap-2 text-xs">
        <span className="font-medium text-muted">{streetName(decision.board.length)} decision</span>
        <CardNames cards={decision.board} />
      </div>
      <dl className="mt-3 grid grid-cols-2 divide-x divide-border rounded border border-border bg-bg text-sm" aria-live="polite">
        <div className="min-w-0 p-2.5">
          <dt className="text-xs text-muted">You played</dt>
          <dd className="font-medium">{chosen ? actionLabel(chosen.action, unitsPerBb) : 'Unavailable'}</dd>
          <dd className="mt-0.5 font-mono font-semibold tabular-nums">{evLabel(chosen?.evBb ?? null)}</dd>
        </div>
        <div className="min-w-0 p-2.5">
          <dt className="text-xs text-muted">Best modeled action</dt>
          <dd className="font-medium">{best ? actionLabel(best.action, unitsPerBb) : 'Unavailable'}</dd>
          {best && <dd className="mt-0.5 font-mono font-semibold tabular-nums">{evLabel(best.evBb)}</dd>}
        </div>
      </dl>
      <dl className="my-2.5 flex flex-wrap items-center justify-between gap-1 text-sm">
        <dt className="text-muted">EV gap from best</dt>
        <dd className="font-mono font-semibold tabular-nums">{evLabel(decision.lossBb, false)}</dd>
      </dl>
      <table className="w-full border-collapse text-left text-xs">
        <caption className="sr-only">Modeled actions for the reviewed decision</caption>
        <thead className="text-muted">
          <tr className="border-b border-border">
            <th scope="col" className="py-2 pr-2 font-medium">Action</th>
            <th scope="col" className="px-1 py-2 text-right font-medium">Frequency</th>
            <th scope="col" className="py-2 pl-2 text-right font-medium">EV</th>
          </tr>
        </thead>
        <tbody className="divide-y divide-border">
          {decision.actions.map(({ action, evBb, probability }) => {
            const played = action.id === decision.choice;
            return <tr key={action.id}>
              <th scope="row" className="py-2 pr-2 font-medium">
                {actionLabel(action, unitsPerBb)}
                {played && <span className="ml-1.5 text-accent">· You</span>}
                {evBb !== null && evBb === decision.bestEvBb && <span className="ml-1.5 text-muted">· Best</span>}
              </th>
              <td className="px-1 py-2 text-right font-mono tabular-nums">{percent(probability)}</td>
              <td className="py-2 pl-2 text-right font-mono tabular-nums">
                {evBb === null ? <span className="text-muted"><span className="sr-only">Unavailable</span><span aria-hidden="true">—</span></span> : evLabel(evBb)}
              </td>
            </tr>;
          })}
        </tbody>
      </table>
      <p className="mt-2 border-t border-border pt-2.5 text-xs leading-relaxed text-muted">
        EV is final stack minus stack behind at the study root. Later decisions follow the frozen strategy.
      </p>
      {decisionCheckSource && <DecisionCheck source={decisionCheckSource} path={decision.path}
        actor={hero} comboKey={heroKey} actions={decision.actions.map(row => row.action)} chosenActionId={decision.choice} />}
    </>}
  </section>;
}

type RangeView = LiveSeat | 'opponent';

function CurrentRanges({ frame }: { frame: LiveFrame }) {
  const titleId = useId();
  const [view, setView] = useState<RangeView>('opponent');
  const [filter, setFilter] = useState('');
  const [page, setPage] = useState(0);
  const weights = view === 'opponent' ? frame.opponentRange : frame.ranges[view];
  const rows = useMemo(() => weights.map(({ comboKey, weight }) => {
    const cards = cardsForCombo(comboKey);
    const [high, low] = cards.map(cardToStr);
    const handClass = high[0] + low[0] + (high[0] === low[0] ? '' : high[1] === low[1] ? 's' : 'o');
    return { comboKey, cards, weight, terms: [high + low, low + high, handClass].map(term => term.toLowerCase()) };
  }).sort((a, b) => b.weight - a.weight || b.comboKey - a.comboKey), [weights]);
  const query = filter.toLowerCase().replace(/\s/g, '');
  const matching = query ? rows.filter(row => row.terms.some(term => term.includes(query))) : rows;
  const pages = Math.ceil(matching.length / pageSize);
  const shownPage = Math.max(0, Math.min(page, pages - 1));
  const start = shownPage * pageSize;
  const visible = matching.slice(start, start + pageSize);
  const options = [
    { value: 'opponent', label: 'Opponent vs. you' },
    { value: 0, label: frame.hero === 0 ? 'OOP (you)' : 'OOP' },
    { value: 1, label: frame.hero === 1 ? 'IP (you)' : 'IP' },
  ] as const;

  return <section className={panel} aria-labelledby={titleId}>
    <div className="flex items-baseline justify-between gap-2">
      <h2 id={titleId} className="text-sm font-semibold">Current ranges</h2>
      <p role="status" className="text-xs tabular-nums text-muted">
        {rows.length.toLocaleString('en-US')} {rows.length === 1 ? 'combo' : 'combos'}
      </p>
    </div>
    <div role="group" aria-label="Range view" className="mt-3 flex flex-wrap gap-1.5">
      {options.map(({ value, label }) => <button key={value} type="button" aria-pressed={view === value}
        onClick={() => { setView(value); setPage(0); }}
        className={`min-h-10 rounded border border-border px-2.5 text-xs font-medium text-muted hover:text-fg aria-pressed:border-accent/40 aria-pressed:bg-accent/10 aria-pressed:text-accent ${focusRing}`}>
        {label}
      </button>)}
    </div>
    <p className="my-2 text-xs leading-relaxed text-muted">
      {view === 'opponent' ? 'Opponent weights given the board, actions taken and your cards.' : 'Public weights given the board and actions taken.'}
    </p>
    {rows.length > 0 && <label className="grid gap-1 text-xs text-muted">
      <span className="sr-only">Filter combos</span>
      <input type="search" placeholder="Filter combos, e.g. AKs or AsKh" className={field} value={filter}
        onChange={event => { setFilter(event.target.value); setPage(0); }} />
    </label>}
    {visible.length > 0 ? <>
      <table className="mt-2 w-full border-collapse text-left text-xs">
        <caption className="sr-only">Exact combos sorted by normalized weight</caption>
        <thead className="text-muted">
          <tr className="border-b border-border">
            <th scope="col" className="py-2 font-medium">Combo</th>
            <th scope="col" className="py-2 text-right font-medium">Range share</th>
          </tr>
        </thead>
        <tbody className="divide-y divide-border">
          {visible.map(({ comboKey, cards, weight }) => <tr key={comboKey}>
            <th scope="row" className="py-1.5 font-normal"><CardNames cards={cards} /></th>
            <td title={String(weight)} className="py-1.5 text-right font-mono tabular-nums">{percent(weight, 4)}</td>
          </tr>)}
        </tbody>
      </table>
      {(pages > 1 || query) && <div className="mt-1 flex items-center justify-between gap-2 border-t border-border pt-2">
        <span className="text-xs tabular-nums text-muted" role="status">
          {start + 1}–{start + visible.length} of {matching.length.toLocaleString('en-US')}
        </span>
        {pages > 1 && <div className="flex gap-1">
          <button type="button" aria-label="Previous combo page" disabled={shownPage === 0}
            className={`grid h-10 w-10 place-items-center rounded border border-border hover:bg-surface-2 disabled:opacity-40 ${focusRing}`}
            onClick={() => setPage(shownPage - 1)}><ChevronLeft className="size-4" aria-hidden="true" /></button>
          <button type="button" aria-label="Next combo page" disabled={shownPage >= pages - 1}
            className={`grid h-10 w-10 place-items-center rounded border border-border hover:bg-surface-2 disabled:opacity-40 ${focusRing}`}
            onClick={() => setPage(shownPage + 1)}><ChevronRight className="size-4" aria-hidden="true" /></button>
        </div>}
      </div>}
    </> : <p role="status" className="border-t border-border pt-2.5 text-sm text-muted">
      {rows.length === 0 ? 'No combos have positive reach on this line.' : 'No combos match the filter.'}
    </p>}
  </section>;
}

export function LiveReview({ frame, unitsPerBb, decisionCheckSource }: {
  frame: LiveFrame;
  unitsPerBb: number;
  decisionCheckSource?: DecisionCheckSource;
}) {
  return <aside id="live-review" aria-label="Live hand review" data-live-review className="min-w-0 scroll-mt-20 space-y-3 text-fg">
    <DecisionReview frame={frame} unitsPerBb={unitsPerBb} decisionCheckSource={decisionCheckSource} />
    <CurrentRanges frame={frame} />
  </aside>;
}
