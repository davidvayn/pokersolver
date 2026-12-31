import { Coins, History } from 'lucide-react';
import { CARD_SUIT_NAMES, PokerCard } from '@/components/cards/PokerCard';
import { LastDecision } from './LiveReview';
import { cardRank, cardSuit, RANKS } from '@/lib/cards';
import { cardsForCombo } from '@/lib/postflop/live-ranges';
import type { LiveFrame, LiveSeat } from '@/lib/postflop/live-types';
import { actionLabel, pathEventLabel, streetName } from '@/lib/postflop/study';
import type { CoreAction } from '@/lib/postflop/types';

const amountFormat = new Intl.NumberFormat('en-US', { maximumFractionDigits: 3 });
const actionBorders = {
  fold: 'border-t-fold',
  check: 'border-t-check',
  call: 'border-t-call',
  bet: 'border-t-raise',
  raise: 'border-t-raise',
  allIn: 'border-t-allin',
} satisfies Record<CoreAction['kind'] | 'allIn', string>;
const spokenRanks: Record<string, string> = {
  T: 'Ten', J: 'Jack', Q: 'Queen', K: 'King', A: 'Ace',
};

function bb(chips: number, unitsPerBb: number): string {
  return `${amountFormat.format(chips / unitsPerBb)} bb`;
}

function seatPosition(seat: LiveSeat): string {
  return seat === 0 ? 'OOP' : 'IP';
}

function CardRow({ cards, slots, label }: {
  cards: readonly number[] | null;
  slots: number;
  label: string;
}) {
  const description = cards?.map(card => {
    const rank = RANKS[cardRank(card)];
    return `${spokenRanks[rank] ?? rank} of ${CARD_SUIT_NAMES[cardSuit(card)]}`;
  }).join(', ') ?? 'Two face-down cards';

  return (
    <div
      role="img"
      aria-label={`${label}, ${description}`}
      className="flex gap-1 sm:gap-1.5"
    >
      {Array.from({ length: slots }, (_, index) => (
        <PokerCard key={index} card={cards?.[index]} hidden={cards === null} />
      ))}
    </div>
  );
}

function TableSeat({ seat, frame, unitsPerBb }: {
  seat: LiveSeat;
  frame: LiveFrame;
  unitsPerBb: number;
}) {
  const { hero, heroKey, opponentKey, state, settlement } = frame;
  const isHero = seat === hero;
  const key = isHero ? heroKey : state.phase === 'showdown' && settlement ? opponentKey : null;
  const owner = isHero ? 'You' : 'Opponent';
  const active = state.toAct === seat;

  return (
    <div
      className={`relative w-fit max-w-full rounded-xl border bg-black/40 px-2.5 py-2 text-white shadow-card sm:px-3.5 ${active ? 'border-white/70' : 'border-white/15'}`}
      role="group"
      aria-label={`${owner}, ${seatPosition(seat)}`}
    >
      <div className="mb-1.5 flex items-center gap-2 px-0.5">
        <span className="text-sm font-semibold">{owner}</span>
        <span className="rounded border border-white/25 px-1.5 py-0.5 text-[11px] font-semibold leading-none text-white/90">
          {seatPosition(seat)}
        </span>
      </div>
      <div className="flex items-stretch gap-2.5 sm:gap-4">
        <CardRow cards={key === null ? null : cardsForCombo(key)} slots={2} label={isHero ? 'Your hand' : 'Opponent hand'} />
        <dl className="min-w-0 self-center text-xs leading-tight tabular-nums">
          <dt className="text-white/80">{settlement ? 'Stack before payout' : 'Stack'}</dt>
          <dd className="mb-1 font-semibold sm:mb-1.5">{bb(state.stacks[seat], unitsPerBb)}</dd>
          <dt className="text-white/80">Street wager</dt>
          <dd className="font-semibold">{bb(state.streetBets[seat], unitsPerBb)}</dd>
        </dl>
      </div>
    </div>
  );
}

function ActionHistory({ frame, unitsPerBb }: { frame: LiveFrame; unitsPerBb: number }) {
  const { path, startPath, state } = frame;
  const rootCards = state.board.length - path.filter(id => id.startsWith('card:')).length;
  const groups = [
    { name: 'Study line', start: 0, end: startPath.length },
    { name: 'This hand', start: startPath.length, end: path.length },
  ];

  return (
    <section aria-label="Action history" className="rounded-lg border border-border bg-surface px-3 py-3 sm:px-4">
      <h3 className="flex items-center gap-2 text-sm font-semibold">
        <History className="h-4 w-4 text-muted" aria-hidden="true" />
        Action history
      </h3>
      {path.length === 0 && <p className="mt-1.5 text-sm text-muted">No actions yet.</p>}
      {groups.filter(({ start, end }) => start < end).map(({ name, start, end }) => (
        <div key={name} className="mt-2.5">
          <p className="mb-1.5 text-xs font-medium text-muted">{name}</p>
          <ol role="list" aria-label={name} className="flex flex-wrap gap-1.5">
            {path.slice(start, end).map((id, offset) => (
              <li key={start + offset} className="rounded-md border border-border bg-surface-2 px-2 py-1 text-xs tabular-nums">
                {id.startsWith('wager:')
                  ? `Wager to ${bb(Number(id.slice(6)), unitsPerBb)}`
                  : pathEventLabel(path, start + offset, rootCards)}
              </li>
            ))}
          </ol>
        </div>
      ))}
    </section>
  );
}

function tableStatus(frame: LiveFrame, busy: boolean): string {
  const { settlement, hero, state } = frame;
  if (settlement) {
    if (settlement.winner === null) return 'Split pot at showdown';
    const heroWins = settlement.winner === hero;
    if (state.phase === 'fold') return heroWins ? 'Opponent folds. You win.' : 'You fold. Opponent wins.';
    return heroWins ? 'You win at showdown' : 'Opponent wins at showdown';
  }
  if (busy) return 'Playing the hand…';
  if (state.phase === 'chance') return 'Dealing the next card…';
  return state.toAct === hero ? 'Your turn' : 'Opponent to act';
}

export function LiveTable({ frame, unitsPerBb, busy, onAction }: {
  frame: LiveFrame;
  unitsPerBb: number;
  busy: boolean;
  onAction: (actionId: string) => void;
}) {
  const { state, hero, settlement, actions } = frame;
  const opponent = hero === 0 ? 1 : 0;
  const pot = state.potBeforeStreet + (settlement
    ? 2 * Math.min(...state.streetBets)
    : state.streetBets[0] + state.streetBets[1]);
  const street = streetName(state.board.length);
  const canAct = !settlement && state.phase === 'decision' && state.toAct === hero;

  return (
    <section data-live-table aria-label="Live table" className="min-w-0 space-y-3">
      <div className="relative grid justify-items-center gap-3 overflow-hidden rounded-[2rem] border border-felt/80 bg-felt bg-[radial-gradient(ellipse_at_center,transparent_5%,rgb(0_0_0/0.35)_100%)] px-2 py-3.5 shadow-inner sm:gap-4 sm:px-5 sm:py-4">
        <div aria-hidden="true" className="pointer-events-none absolute inset-1.5 rounded-[1.65rem] border border-white/15 sm:inset-2" />
        <TableSeat seat={opponent} frame={frame} unitsPerBb={unitsPerBb} />
        <div className="relative grid justify-items-center gap-2">
          <div className="flex items-center gap-2 rounded-full bg-black/55 px-3 py-1.5 text-sm text-white shadow-card">
            <Coins className="h-4 w-4 text-white/80" aria-hidden="true" />
            <span className="text-white/90">{settlement ? 'Final pot' : 'Pot'}</span>
            <strong className="tabular-nums">{bb(pot, unitsPerBb)}</strong>
          </div>
          <CardRow cards={state.board} slots={5} label={`${street} board`} />
          <span className="rounded-full bg-black/40 px-2.5 py-0.5 text-xs font-semibold text-white">{street}</span>
        </div>
        <TableSeat seat={hero} frame={frame} unitsPerBb={unitsPerBb} />
      </div>

      <div className="rounded-lg border border-border bg-surface px-3 py-3 sm:px-4">
        <p role="status" className="text-sm font-semibold">{tableStatus(frame, busy)}</p>
        {canAct && (
          <div role="group" aria-label="Legal actions" className="mt-2 grid grid-cols-[repeat(auto-fit,minmax(7rem,1fr))] gap-2">
            {actions.map(action => (
              <button
                key={action.id}
                data-live-action={action.id}
                type="button"
                onClick={() => onAction(action.id)}
                disabled={busy}
                className={`min-h-12 rounded-md border border-border border-t-[3px] bg-surface-2 px-2.5 py-2 text-sm font-semibold tabular-nums text-fg transition-colors hover:bg-surface focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent focus-visible:ring-offset-2 focus-visible:ring-offset-surface disabled:cursor-not-allowed disabled:opacity-60 ${actionBorders[action.allIn ? 'allIn' : action.kind]}`}
              >
                {actionLabel(action, unitsPerBb, state)}
              </button>
            ))}
          </div>
        )}
        {settlement && (
          <div className="mt-2 border-t border-border pt-2.5">
            <p className="text-xs font-medium text-muted">Net from study root</p>
            <dl className="mt-1 flex flex-wrap gap-x-6 gap-y-1 text-sm tabular-nums">
              {([hero, opponent] as const).map(seat => {
                const net = settlement.netChips[seat];
                return (
                  <div key={seat} className="flex items-baseline gap-2">
                    <dt>{seat === hero ? 'You' : 'Opponent'} · {seatPosition(seat)}</dt>
                    <dd className="font-semibold">{net > 0 ? '+' : ''}{bb(net, unitsPerBb)}</dd>
                  </div>
                );
              })}
            </dl>
          </div>
        )}
        <LastDecision frame={frame} />
      </div>

      <ActionHistory frame={frame} unitsPerBb={unitsPerBb} />
    </section>
  );
}
