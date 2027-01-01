'use client';

import { useEffect, useId, useMemo, useRef, useState, type KeyboardEvent } from 'react';
import { CardSlots } from '@/components/board/CardPicker';
import { RangePreview } from './RangePreview';
import { Select } from '@/components/ui/Select';
import { AppliedOpponent, OpponentRange, opponentForm, opponentInput } from './OpponentRange';
import { cardsForCombo } from '@/lib/postflop/live-ranges';
import { cardToStr, parseBoard } from '@/lib/cards';
import type { CoreSize, FlopInitialization, PostflopGameSpec } from '@/lib/postflop/types';
import {
  DEEP_LINE_LABELS,
  type DeepSetupInput,
  type DeepSetupMetadata,
  type DeepSetupResult,
} from '@/lib/postflop/deep-setup-model';

const focus = 'focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent';
const control = `min-h-11 min-w-0 rounded border border-border bg-bg px-3 text-sm text-fg ${focus}`;
const field = 'grid min-w-0 gap-1 text-xs text-muted';
const disclosure = `flex min-h-9 cursor-pointer list-none items-center rounded text-xs text-muted underline underline-offset-4 ${focus}`;
const setupGrid = 'grid grid-cols-2 items-start gap-2 min-[360px]:[&>div>label]:col-span-1';
const depths = [100, 200].map((depth) => ({ value: String(depth), label: `${depth} BB` }));

export type DeepSetupAction = 'load' | 'solve' | 'play';

interface Props {
  build: (input: DeepSetupInput, signal: AbortSignal) => Promise<DeepSetupResult>;
  onLoad: (result: DeepSetupResult, heroSeat: 0 | 1, action: DeepSetupAction, initialization?: FlopInitialization) => void;
  disabled?: boolean;
  initial?: Pick<DeepSetupInput, 'depth' | 'line'>;
  loaded?: Pick<DeepSetupResult, 'metadata' | 'hero'> & { preferredSeat?: 0 | 1; initialization?: FlopInitialization };
  inline?: boolean;
}

export function DeepSetup({ build, onLoad, disabled, initial, loaded, inline }: Props) {
  const current = loaded?.metadata;
  const [opponent, setOpponent] = useState(() => opponentForm(current?.adjustment));
  function clearCounts() {
    if (opponent.source === 'observed') setOpponent({ ...opponent, taken: '', opportunities: '' });
    setError(null);
  }
  const [depth, setDepth] = useState<DeepSetupInput['depth']>(current?.depth ?? initial?.depth ?? 100);
  const [line, setLine] = useState<DeepSetupInput['line']>(current?.line ?? initial?.line ?? 'single');
  const [useRangeModel, setUseRangeModel] = useState(loaded?.initialization === 'conditioned');
  const [expanded, setExpanded] = useState(current ? current.expanded === true : true);
  const [board, setBoard] = useState(current?.board.map(cardToStr).join(' ') ?? 'Ac Jd 7h');
  const [heroCards, setHeroCards] = useState(
    loaded?.hero ? cardsForCombo(loaded.hero.comboKey).map(cardToStr).join(' ') : '',
  );
  const [heroSeat, setHeroSeat] = useState<0 | 1>(
    loaded?.hero?.seat ?? loaded?.preferredSeat ?? (current?.adjustment?.seat === 0 ? 1 : 0),
  );
  const opponentSeat = heroSeat === 0 ? 1 : 0;
  const [pending, setPending] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [rangesOpen, setRangesOpen] = useState(false);
  const [bettingOpen, setBettingOpen] = useState(false);
  const [preview, setPreview] = useState<{ input: DeepSetupInput; result?: DeepSetupResult; error?: string }>();
  const request = useRef<AbortController | null>(null);
  const applyNote = useId();

  useEffect(() => () => request.current?.abort(), []);
  useEffect(() => {
    if (disabled) request.current?.abort();
  }, [disabled]);

  const prepared = useMemo(() => {
    try {
      const hero = heroCards.trim() ? { seat: heroSeat, cards: heroCards } : undefined;
      const input: DeepSetupInput = {
        depth,
        line,
        board,
        hero,
        opponent: opponentInput({ depth, line, seat: heroSeat === 0 ? 1 : 0 }, opponent),
        ...(expanded ? { expanded: true } : {}),
      };
      return { input };
    } catch (caught) {
      return { error: caught instanceof Error ? caught.message : String(caught) };
    }
  }, [depth, line, board, heroSeat, heroCards, opponent, expanded]);

  const input = prepared.input;
  const currentPreview = input && preview?.input === input ? preview : undefined;
  const previewEnabled = inline || rangesOpen || bettingOpen;
  const previewError = prepared.error || currentPreview?.error;
  useEffect(() => {
    if (!previewEnabled || !input || disabled || pending || currentPreview) return;
    const controller = new AbortController();
    const timer = setTimeout(() => {
      build(input, controller.signal)
        .then((result) => {
          if (!controller.signal.aborted) setPreview({ input, result });
        })
        .catch((caught) => {
          if (!controller.signal.aborted)
            setPreview({ input, error: caught instanceof Error ? caught.message : String(caught) });
        });
    }, 160);
    return () => {
      clearTimeout(timer);
      controller.abort();
    };
  }, [previewEnabled, build, input, disabled, pending, currentPreview]);

  async function load(action: DeepSetupAction) {
    if (disabled || request.current || opponent.pending) return;
    if (!input) {
      setError(prepared.error ?? 'Check the flop inputs.');
      return;
    }
    const controller = new AbortController();
    request.current = controller;
    setError(null);
    setPending(true);
    try {
      const result = currentPreview?.result ?? (await build(input, controller.signal));
      if (!controller.signal.aborted) {
        setPreview({ input, result });
        onLoad(result, heroSeat, action, expanded && useRangeModel ? 'conditioned' : undefined);
      }
    } catch (caught) {
      if (!controller.signal.aborted) setError(caught instanceof Error ? caught.message : String(caught));
    } finally {
      request.current = null;
      setPending(false);
    }
  }

  function loadOnEnter(event: KeyboardEvent<HTMLFieldSetElement>) {
    if (
      event.defaultPrevented ||
      event.key !== 'Enter' ||
      event.nativeEvent.isComposing ||
      !(event.target instanceof HTMLInputElement) ||
      event.target.type !== 'text'
    )
      return;
    event.preventDefault();
    void load(inline ? 'solve' : 'load');
  }

  function changeDepth(value: string) {
    clearCounts();
    setDepth(value === '100' ? 100 : 200);
  }

  const lineField = (
    <label className={field}>
      Preflop line
      <select
        className={control}
        value={line}
        onChange={(event) => {
          clearCounts();
          setLine(event.target.value as DeepSetupInput['line']);
        }}
      >
        {Object.entries(DEEP_LINE_LABELS).map(([value, label]) => (
          <option key={value} value={value}>
            {label}
          </option>
        ))}
      </select>
    </label>
  );
  const heroSeatField = (
    <label className={field}>
      Hero seat
      <select
        className={control}
        value={heroSeat}
        onChange={(event) => {
          clearCounts();
          setHeroSeat(event.target.value === '0' ? 0 : 1);
        }}
      >
        <option value={0}>OOP (BB)</option>
        <option value={1}>IP (BTN)</option>
      </select>
    </label>
  );
  const bettingField = (
    <label className={field}>
      Betting menu
      <select
        className={control}
        value={expanded ? 'adaptive' : 'compact'}
        onChange={(event) => {
          setExpanded(event.target.value === 'adaptive');
          setError(null);
        }}
      >
        <option value="adaptive">Adaptive + raises</option>
        <option value="compact">Compact</option>
      </select>
    </label>
  );
  const opponentFields = (
    <OpponentRange
      inline
      depth={depth}
      line={line}
      seat={opponentSeat}
      control={control}
      field={field}
      form={opponent}
      change={(next) => {
        setOpponent(next);
        setError(null);
      }}
    />
  );
  const options = (
    <details className="min-w-0">
      <summary className={disclosure}>Options</summary>
      <div className="max-w-prose space-y-2 pb-1 text-xs text-muted">
        <label className={`${field} w-full max-w-56`}>
          Exact hero combo (optional)
          <input
            className={`${control} font-mono`}
            value={heroCards}
            onChange={(event) => {
              setHeroCards(event.target.value);
              setError(null);
            }}
            spellCheck={false}
            autoComplete="off"
            placeholder="As Kh"
          />
        </label>
      </div>
    </details>
  );
  const bettingPreview = (
    <details className="min-w-0 open:basis-full" onToggle={(event) => setBettingOpen(event.currentTarget.open)}>
      <summary className={disclosure}>Betting tree</summary>
      <div className="max-w-prose space-y-2 pb-2 text-xs text-muted">
        <p>
          {expanded
            ? 'Flop sizes adapt to the pot and effective stack. Expanded solves can use up to 4 GB of working memory.'
            : 'The compact tree uses one percentage-of-pot bet per street and allows no raises. It uses a working-memory budget of at least 2 GiB.'}
        </p>
        <p>
          Both menus keep every unblocked weighted combo. The NashConv target is ≤0.5% of the starting pot or your
          stricter setting. The check covers the full {expanded ? 'expanded' : 'compact'} tree for the selected sizes.
        </p>
        {currentPreview?.result && <DeepBettingPreview game={currentPreview.result.game} />}
        {expanded && <label className="flex min-h-10 items-center gap-2 text-fg">
          <input type="checkbox" className={focus} checked={useRangeModel} onChange={event => setUseRangeModel(event.target.checked)} />
          <span>Use history and range model <span className="text-muted">(experimental, may take longer)</span></span>
        </label>}
        {bettingOpen && !currentPreview?.result && !previewError && <p role="status">Preparing betting sizes…</p>}
        {bettingOpen && previewError && !inline && !rangesOpen && <p role="alert">{previewError}</p>}
      </div>
    </details>
  );
  const actions = (
    <div className="flex flex-wrap items-center gap-x-2 gap-y-1">
      {inline && (
        <>
          <button
            type="button"
            className={`study-button-primary ${focus} disabled:opacity-50`}
            disabled={opponent.pending}
            aria-describedby={applyNote}
            onClick={() => void load('solve')}
          >
            Solve flop
          </button>
          <button
            type="button"
            className={`study-button-secondary ${focus} disabled:opacity-50`}
            disabled={opponent.pending}
            aria-describedby={applyNote}
            onClick={() => void load('play')}
          >
            Solve and play
          </button>
        </>
      )}
      <button
        type="button"
        className={`${inline ? 'min-h-11 rounded px-2 text-sm text-muted underline underline-offset-4' : 'study-button-secondary'} ${focus} disabled:opacity-50`}
        disabled={opponent.pending}
        aria-describedby={applyNote}
        onClick={() => void load('load')}
      >
        {inline ? 'Load ranges' : 'Load deep flop'}
      </button>
      <p id={applyNote} className="sr-only">
        Replaces the board, ranges, pot, stacks and betting menu and resets the line.
      </p>
      {pending && (
        <p role="status" className="text-xs text-muted">
          Preparing weighted flop ranges…
        </p>
      )}
    </div>
  );

  if (inline) {
    const cards = parseBoard(board);
    return (
      <>
        <fieldset onKeyDown={loadOnEnter} disabled={disabled || pending} className="solver-spot-toolbar min-w-0">
          <legend className="sr-only">Deep heads-up flop setup</legend>
          <div className="solver-settings solver-study-settings">
            <div className="solver-settings-heading !justify-start">
              <span className="ui-field-label">Board</span>
              <Select
                label="Starting depth"
                hideLabel
                value={String(depth)}
                onChange={changeDepth}
                options={depths}
                disabled={disabled || pending}
              />
            </div>
            <div className="solver-board" role="group" aria-label="Starting flop">
              <CardSlots
                count={3}
                cards={cards}
                used={new Set(cards)}
                onChange={(next) => {
                  setBoard(next.map(cardToStr).join(' '));
                  setError(null);
                }}
                size="xl"
              />
            </div>
          </div>
          <div className="min-w-0 space-y-2">
            <div className={`${setupGrid} xl:grid-cols-4`}>
              {lineField}
              {heroSeatField}
              {bettingField}
              {opponentFields}
            </div>

            <div className="flex flex-wrap items-center gap-x-3">
              {actions}
              {options}
              {bettingPreview}
              {currentPreview?.result && <DeepSetupSummary compact metadata={currentPreview.result.metadata} />}
            </div>
            {(error || currentPreview?.error || bettingOpen && prepared.error) && (
              <p role="alert" className="text-sm">
                {error || currentPreview?.error || prepared.error}
              </p>
            )}
          </div>
        </fieldset>
        {currentPreview?.result && (
          <div className="space-y-2 pt-1">
            <RangePreview game={currentPreview.result.game} />
          </div>
        )}
      </>
    );
  }

  return (
    <details open={initial ? true : undefined} className="min-w-0 rounded-lg border border-border bg-surface px-4">
      <summary className={`min-h-11 cursor-pointer rounded py-3 text-sm font-semibold ${focus}`}>
        Deep heads-up flop setup
      </summary>
      <fieldset
        onKeyDown={loadOnEnter}
        disabled={disabled || pending}
        className="min-w-0 space-y-2 border-t border-border py-2"
      >
        <legend className="sr-only">Deep heads-up flop setup</legend>
        <div className={`${setupGrid} sm:grid-cols-4`}>
          <label className={field}>
            Starting depth
            <select className={control} value={depth} onChange={(event) => changeDepth(event.target.value)}>
              {depths.map((option) => (
                <option key={option.value} value={option.value}>
                  {option.label}
                </option>
              ))}
            </select>
          </label>
          {lineField}
          <label className={field}>
            Flop cards
            <input
              className={`${control} font-mono`}
              value={board}
              onChange={(event) => {
                setBoard(event.target.value);
                setError(null);
              }}
              spellCheck={false}
              autoComplete="off"
              placeholder="Ac Jd 7h"
            />
          </label>
          {heroSeatField}
        </div>
        <div className="grid grid-cols-2 items-start gap-2 sm:grid-cols-4">
          {bettingField}
          {opponentFields}
        </div>
        <div className="flex flex-wrap items-center gap-x-3">
          {actions}
          {options}
          {bettingPreview}
          <details className="min-w-0 open:basis-full" onToggle={(event) => setRangesOpen(event.currentTarget.open)}>
            <summary className={disclosure}>Preview ranges</summary>
            {rangesOpen && (
              currentPreview?.result ? <RangePreview game={currentPreview.result.game} /> : (
                <p role={prepared.error || currentPreview?.error ? 'alert' : 'status'} className="pb-2 text-xs text-muted">
                  {prepared.error || currentPreview?.error || 'Preparing weighted flop ranges…'}
                </p>
              )
            )}
          </details>
        </div>
        {error && (
          <p role="alert" className="text-sm">
            {error}
          </p>
        )}
      </fieldset>
    </details>
  );
}

const streets = ['Flop', 'Turn', 'River'];
const seats = ['OOP (BB)', 'IP (BTN)'];

function bettingSizes(sizes: CoreSize[], unitsPerBb: number, effectiveStack: number) {
  return sizes.map((size) => {
    if (size.kind === 'pot') return `${size.basisPoints / 100}%`;
    return size.chips >= effectiveStack ? 'All-in' : `to ${size.chips / unitsPerBb} BB`;
  }).join(', ');
}

export function DeepBettingPreview({ game }: { game: PostflopGameSpec }) {
  const { maxRaises, includeAllIn, streets: grids } = game.betting;
  const canRaise = maxRaises !== 0;
  const laterStreetsHaveSizedRaises = grids.slice(1).some((grid) => grid.raises.some((sizes) => sizes.length > 0));
  const effectiveStack = Math.min(...game.stacks);
  const sizes = (entries: CoreSize[]) => bettingSizes(entries, game.unitsPerBb, effectiveStack);
  return (
    <div className="space-y-2">
      <table className="w-full max-w-sm text-left">
        <caption className="sr-only">Configured bets and raises by street and seat</caption>
        <thead>
          <tr>
            <th scope="col" className="pb-1 pr-2">Street</th>
            {seats.map((seat) => <th key={seat} scope="col" className="pb-1 pr-2">{seat}</th>)}
          </tr>
        </thead>
        <tbody>
          {grids.map(({ bets, raises }, street) => (
            <tr key={streets[street]} className="border-t border-border align-top">
              <th scope="row" className="py-1 pr-2">{streets[street]}</th>
              {([0, 1] as const).map((seat) => (
                <td key={seat} className="py-1 pr-2">
                  <div>{bets[seat].length > 0 ? `Bet ${sizes(bets[seat])}` : 'No sized bets'}</div>
                  {raises[seat].length > 0 && <div>Raise {sizes(raises[seat])}</div>}
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
      <p>
        {maxRaises === null ? 'Unlimited raises where offered.' : maxRaises === 0 ? 'Zero raises.' :
          `Up to ${maxRaises} ${maxRaises === 1 ? 'raise' : 'raises'} per street where offered.`}{' '}
        {includeAllIn && (canRaise ? 'All-in bets and raises appear where legal.' : 'All-in bets appear where legal.')}{' '}
        {canRaise && !laterStreetsHaveSizedRaises && (includeAllIn
          ? 'Turn and river raises are all-in only.'
          : 'Turn and river have no raises.')}{' '}
        {canRaise && 'Raise percentages use the pot after calling.'}
      </p>
    </div>
  );
}

export function DeepSetupSummary({ metadata, compact }: { metadata: DeepSetupMetadata; compact?: boolean }) {
  const { depth, line, board, potBb, stackBb, usedCombos, adjustment } = metadata;
  const percent = new Intl.NumberFormat('en', { style: 'percent', maximumFractionDigits: 1 });
  const details = (
    <>
      <p className="text-muted">Unblocked combos · BB {usedCombos[0]} · BTN {usedCombos[1]}</p>
      <AppliedOpponent metadata={metadata} />
      <p className="text-muted">
        NashConv applies to the loaded ranges and selected postflop betting tree. The preflop ranges use a simplified
        continuation model.
      </p>
    </>
  );
  if (compact)
    return (
      <div className="flex min-w-0 flex-wrap items-baseline gap-x-3 text-xs text-muted">
        <p>
          Pot {potBb} BB · {stackBb} BB behind
        </p>
        {adjustment && (
          <p>
            {adjustment.status === 'wider'
              ? `${adjustment.seat === 0 ? 'BB' : 'BTN'} ${percent.format(adjustment.baselineRate)} → ${percent.format(adjustment.appliedRate)}`
              : `Opponent baseline ${percent.format(adjustment.baselineRate)}`}
          </p>
        )}
        <details className="min-w-0">
          <summary className={disclosure}>Range details</summary>
          <div className="max-w-prose space-y-1 pb-2">{details}</div>
        </details>
      </div>
    );
  return (
    <div className="space-y-1 rounded-lg border border-border bg-surface p-3 text-xs">
      <p className="font-semibold">
        {depth} BB heads-up · {DEEP_LINE_LABELS[line]} · {board.map(cardToStr).join(' ')}
      </p>
      <p className="text-muted">Pot {potBb} BB · {stackBb} BB behind per seat</p>
      {details}
    </div>
  );
}
