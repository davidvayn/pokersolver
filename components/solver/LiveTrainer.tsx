'use client';

import { useEffect, useRef, useState } from 'react';
import { ArrowLeft, RotateCcw } from 'lucide-react';
import { PokerCard } from '@/components/cards/PokerCard';
import { cardToStr } from '@/lib/cards';
import { cardsForCombo } from '@/lib/postflop/live-ranges';
import type { LiveSeat } from '@/lib/postflop/live-types';
import { usesExpandedChartTree, type PostflopStudy, type StudyState } from '@/lib/postflop/session';
import { streetName } from '@/lib/postflop/study';
import type { DecisionCheckSource } from './DecisionCheck';
import { LiveReview } from './LiveReview';
import { LiveTable } from './LiveTable';

const focus = 'focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent disabled:opacity-50';
const primary = `study-button-primary ${focus}`;
const secondary = `study-button-secondary ${focus}`;

interface Props {
  study: PostflopStudy;
  state: StudyState;
  /** Only Solver can open the played line directly in its strategy explorer. */
  onReturn?: (playedLine?: string[]) => void;
  onChangeSpot?: () => void;
  decisionCheckSource?: DecisionCheckSource;
  initialHero?: { seat: LiveSeat; comboKey: number };
}

/** A second cursor on the same qualified worker. No separate solve or chart. */
export function LiveTrainer({ study, state, onReturn, onChangeSpot, decisionCheckSource, initialHero }: Props) {
  const { live, livePending, liveError, view, snapshot } = state;
  const adjustment = state.deep?.metadata.adjustment;
  const defaultSeat = adjustment ? (adjustment.seat === 0 ? 1 : 0) : view?.state.toAct;
  const [hero, setHero] = useState<LiveSeat>(initialHero?.seat ?? state.deep?.preferredSeat ?? defaultSeat ?? 0);
  const [key, setKey] = useState(initialHero ? String(initialHero.comboKey) : '');
  const [handNumber, setHandNumber] = useState(0);
  const status = useRef<HTMLHeadingElement>(null);
  // Every game produced by the public study editor uses milli-BB.
  const units = 1000;
  useEffect(() => {
    if (livePending) return;
    status.current?.focus({ preventScroll: true });
    if (!live?.feedback.length) status.current?.scrollIntoView({ block: 'nearest' });
  }, [live, livePending]);
  if (!snapshot?.quality.qualified || view?.state.phase !== 'decision' || view.zeroReach) return null;

  const { board, streetBets, potBeforeStreet, stacks, toAct } = view.state;
  const seatName = (seat: LiveSeat) => seat === 0 ? 'OOP' : 'IP';
  const fixedCombo = initialHero?.seat === hero ? initialHero.comboKey : undefined;
  const comboOptions = hero === toAct ? view.rows.filter(row => row.posteriorWeight > 0).map(row => row.comboKey)
    : fixedCombo === undefined ? [] : [fixedCombo];
  const deal = () => {
    if (study.dealLive(hero, key ? Number(key) : undefined)) setHandNumber(n => n + 1);
  };
  const quality = (100 * snapshot.quality.attainedPotFraction).toFixed(3);
  const handOver = !!live?.settlement;

  return <section data-live-trainer aria-label="Live solver" className="min-w-0 space-y-4 text-fg">
    <div className="flex flex-wrap items-center justify-between gap-3">
      <div>
        <h2 ref={status} tabIndex={-1} className="scroll-mt-20 text-lg font-semibold outline-none">
          {live ? handOver ? 'Hand complete' : 'Live hand' : 'Play this spot'}
        </h2>
        <p className="mt-1 text-sm text-muted">
          {streetName(board.length)} · {quality}% {usesExpandedChartTree(state) ? 'expanded-tree NashConv' : 'NashConv'} · target ≤{snapshot.quality.requestedPotFraction * 100}% of starting pot
        </p>
        {adjustment && <p className="text-xs text-muted">{seatName(adjustment.seat)} uses the {adjustment.status === 'wider' ? 'widened' : 'baseline'} range.
          {hero === adjustment.seat && ' You are playing that seat.'}</p>}
      </div>
      <div className="flex flex-wrap gap-2">
        {onChangeSpot && <button type="button" className={secondary} onClick={onChangeSpot}>Change spot</button>}
        {onReturn && <button type="button" className={secondary} onClick={() => onReturn()}>
          <ArrowLeft className="size-4" aria-hidden="true" />Back to study
        </button>}
        {live && <button type="button" className={secondary} onClick={() => study.endLive()}>
          {handOver ? 'Change hand setup' : 'End hand'}
        </button>}
        {live && handOver && <button type="button" className={primary} disabled={livePending} onClick={deal}>
          <RotateCcw className="size-4" aria-hidden="true" />Next hand
        </button>}
      </div>
    </div>
    {liveError && <p role="alert" className="rounded border border-border p-3 text-sm">{liveError} Choose a new deal to try again.</p>}
    {live ? <div className="grid min-w-0 items-start gap-4 lg:grid-cols-[minmax(0,3fr)_minmax(21rem,2fr)]">
        <div className="min-w-0 space-y-3">
          <LiveTable frame={live} unitsPerBb={units} busy={livePending} onAction={id => study.actLive(id)} />
          {onReturn && live.settlement && <button type="button" className={secondary} disabled={livePending}
            onClick={() => onReturn(live.path)}>Review played line in Solver</button>}
        </div>
        <LiveReview key={handNumber} frame={live} unitsPerBb={units} decisionCheckSource={decisionCheckSource} />
      </div> : <div className="rounded-lg border border-border bg-surface p-4 sm:p-5">
      <div className="flex flex-wrap items-center gap-x-6 gap-y-3">
        <div className="flex gap-1" aria-label="Board at deal">
          {board.map(card => <PokerCard key={card} card={card} size="md" />)}
        </div>
        <div className="text-sm leading-6">
          <p className="font-semibold">Pot {(potBeforeStreet + streetBets[0] + streetBets[1]) / units} BB · {seatName(toAct!)} acts first</p>
          <p className="text-muted">OOP {stacks[0] / units} BB · IP {stacks[1] / units} BB behind</p>
        </div>
      </div>
      <div className="my-5 flex flex-wrap items-end gap-4">
        <fieldset disabled={livePending}>
          <legend className="mb-2 text-sm font-medium">Your seat</legend>
          <div className="flex gap-1">
            {([0, 1] as const).map(seat => <button type="button" key={seat} aria-pressed={hero === seat}
              onClick={() => {
                if (hero === seat) return;
                setHero(seat);
                setKey(seat === initialHero?.seat ? String(initialHero.comboKey) : '');
              }}
              className={`min-h-11 rounded border border-border px-5 text-sm font-semibold aria-pressed:border-accent aria-pressed:bg-accent/10 aria-pressed:text-accent ${focus}`}>
              {seatName(seat)}
            </button>)}
          </div>
        </fieldset>
        {comboOptions.length > 0 && <label className="grid min-w-0 gap-2 text-sm font-medium">Your cards
          <select disabled={livePending} value={key} onChange={e => setKey(e.target.value)}
            className={`min-h-11 max-w-full rounded border border-border bg-bg px-3 text-fg ${focus}`}>
            <option value="">Deal from range</option>
            {comboOptions.map(comboKey =>
              <option key={comboKey} value={comboKey}>{cardsForCombo(comboKey).map(cardToStr).join(' ')}</option>)}
          </select>
        </label>}
        <button type="button" className={primary} disabled={livePending} onClick={deal}>{livePending ? 'Dealing…' : 'Deal hand'}</button>
      </div>
      <p className="text-sm leading-relaxed text-muted">
        {hero !== toAct && (key ? 'The opponent is dealt from their range, conditioned on your cards. The solver acts first. '
          : 'Both hands are dealt from the current ranges. The solver acts first. ')}
        Each choice updates both ranges and shows your EV against the solved strategy. The quality check covers this spot’s configured actions.
        {onReturn && ' You can return to this decision after playing.'}
      </p>
    </div>}
  </section>;
}
