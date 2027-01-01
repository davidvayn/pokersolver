'use client';

import { useEffect, useId, useMemo, useRef, useState, type KeyboardEvent } from 'react';
import { CardSlots } from '@/components/board/CardPicker';
import { RangePreview } from './RangePreview';
import { Select } from '@/components/ui/Select';
import { AppliedOpponent, OpponentRange, opponentForm, opponentInput } from './OpponentRange';
import { cardsForCombo } from '@/lib/postflop/live-ranges';
import { cardToStr, parseBoard } from '@/lib/cards';
import {
  DEEP_BET_SIZES,
  DEEP_LINE_LABELS,
  DEEP_SUPPORT_OPTIONS,
  type DeepSetupInput,
  type DeepSetupMetadata,
  type DeepSetupResult,
  type DeepSupport,
} from '@/lib/postflop/deep-setup-model';

const focus = 'focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent';
const control = `min-h-11 min-w-0 rounded border border-border bg-bg px-3 text-sm text-fg ${focus}`;
const field = 'grid min-w-0 gap-1 text-xs text-muted';
const disclosure = `flex min-h-9 cursor-pointer list-none items-center rounded text-xs text-muted underline underline-offset-4 ${focus}`;
const depths = [100, 200].map((depth) => ({ value: String(depth), label: `${depth} BB` }));

export type DeepSetupAction = 'load' | 'solve' | 'play';

interface Props {
  build: (input: DeepSetupInput, signal: AbortSignal) => Promise<DeepSetupResult>;
  onLoad: (result: DeepSetupResult, heroSeat: 0 | 1, action: DeepSetupAction) => void;
  disabled?: boolean;
  initial?: Pick<DeepSetupInput, 'depth' | 'line'>;
  loaded?: Pick<DeepSetupResult, 'metadata' | 'hero'> & { preferredSeat?: 0 | 1 };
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
  const [board, setBoard] = useState(current?.board.map(cardToStr).join(' ') ?? 'Ac Jd 7h');
  const [support, setSupport] = useState<DeepSupport>(current?.support ?? 32);
  const [seed, setSeed] = useState(String(current?.seed ?? 1));
  const [heroCards, setHeroCards] = useState(
    loaded?.hero ? cardsForCombo(loaded.hero.comboKey).map(cardToStr).join(' ') : '',
  );
  const [heroSeat, setHeroSeat] = useState<0 | 1>(
    loaded?.hero?.seat ?? loaded?.preferredSeat ?? (current?.adjustment?.seat === 0 ? 1 : 0),
  );
  const opponentSeat = heroSeat === 0 ? 1 : 0;
  const [pending, setPending] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [preview, setPreview] = useState<{ input: DeepSetupInput; result?: DeepSetupResult; error?: string }>();
  const request = useRef<AbortController | null>(null);
  const applyNote = useId();

  useEffect(() => () => request.current?.abort(), []);
  useEffect(() => {
    if (disabled) request.current?.abort();
  }, [disabled]);

  const prepared = useMemo(() => {
    const seedText = support === 'full' ? '1' : seed.trim();
    if (!/^\d+$/.test(seedText)) return { error: 'Enter a whole-number seed from 0 to 4294967295.' };
    try {
      const hero = heroCards.trim() ? { seat: heroSeat, cards: heroCards } : undefined;
      const input: DeepSetupInput = {
        depth,
        line,
        board,
        support,
        seed: Number(seedText),
        hero,
        opponent: opponentInput({ depth, line, seat: heroSeat === 0 ? 1 : 0 }, opponent),
      };
      return { input };
    } catch (caught) {
      return { error: caught instanceof Error ? caught.message : String(caught) };
    }
  }, [support, seed, depth, line, board, heroSeat, heroCards, opponent]);

  const input = prepared.input;
  const currentPreview = input && preview?.input === input ? preview : undefined;
  useEffect(() => {
    if (!inline || !input || disabled || pending || currentPreview) return;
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
  }, [inline, build, input, disabled, pending, currentPreview]);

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
      if (!controller.signal.aborted) onLoad(result, heroSeat, action);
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
  const supportField = (
    <label className={field}>
      Combo support per seat
      <select
        className={control}
        value={support}
        onChange={(event) =>
          setSupport(event.target.value === 'full' ? 'full' : (Number(event.target.value) as DeepSupport))
        }
      >
        {DEEP_SUPPORT_OPTIONS.map((value) => (
          <option key={value} value={value}>
            {value === 'full' ? 'Full support' : `Up to ${value} combos`}
          </option>
        ))}
      </select>
    </label>
  );
  const optionalFields = (
    <div className="grid gap-2 sm:grid-cols-2">
      <label className={field}>
        Sampling seed
        <input
          className={control}
          inputMode="numeric"
          value={seed}
          disabled={support === 'full'}
          onChange={(event) => {
            setSeed(event.target.value);
            setError(null);
          }}
        />
      </label>
      <label className={field}>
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
  );
  const opponentFields = (
    <OpponentRange
      inline={inline}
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
      <summary className={disclosure}>{inline ? 'Options' : 'Model details'}</summary>
      <div className="max-w-prose space-y-2 pb-1 text-xs text-muted">
        {inline && optionalFields}
        <p>
          These ranges use a simplified preflop model. Sampling approximates the weighted preflop ranges. Full support uses
          every unblocked combo with positive weight and can exceed the memory budget.
        </p>
        <p>
          Both seats can bet {DEEP_BET_SIZES.flop} on the flop, {DEEP_BET_SIZES.turn} on the turn and {DEEP_BET_SIZES.river}{' '}
          on the river, or open all-in when legal. The menu allows zero raises. NashConv covers this postflop tree and these
          ranges.
        </p>
        <p>
          Loading sets Standard (≤0.5% NashConv) or keeps a stricter target. The memory budget is at least 1 GiB, or 2 GiB
          with 128+ combos or full support.
        </p>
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
            <div className="grid grid-cols-2 items-start gap-2 xl:grid-cols-4">
              {lineField}
              {heroSeatField}
              {supportField}
              {opponentFields}
            </div>

            <div className="flex flex-wrap items-center gap-x-3">
              {actions}
              {options}
              {currentPreview?.result && <DeepSetupSummary compact metadata={currentPreview.result.metadata} />}
            </div>
            {(error || currentPreview?.error) && (
              <p role="alert" className="text-sm">
                {error || currentPreview?.error}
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
        <div className="grid gap-2 sm:grid-cols-3">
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
        </div>
        <div className="grid gap-2 sm:grid-cols-2">
          {supportField}
          {heroSeatField}
        </div>
        {optionalFields}
        {opponentFields}
        {actions}
        <div className="flex flex-wrap items-center gap-x-3">
          <p className="text-xs text-muted">Simplified preflop ranges · capped postflop betting</p>
          {options}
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

export function DeepSetupSummary({ metadata, compact }: { metadata: DeepSetupMetadata; compact?: boolean }) {
  const {
    depth,
    line,
    board,
    potBb,
    stackBb,
    support,
    seed,
    usedCombos,
    availableCombos,
    retainedWeightFraction,
    adjustment,
  } = metadata;
  const percent = new Intl.NumberFormat('en', { style: 'percent', maximumFractionDigits: 1 });
  const sampling = support !== 'full' && usedCombos.some((count, seat) => count < availableCombos[seat]);
  const details = (
    <>
      <p className="text-muted">
        {potBb} BB starting pot · {stackBb} BB behind per seat ·{' '}
        {sampling ? `Stratified sample, seed ${seed}` : 'Full unblocked support'}
      </p>
      <ul className="flex flex-wrap gap-x-4 gap-y-1 text-muted" aria-label="Weighted combo coverage">
        {(['OOP (BB)', 'IP (BTN)'] as const).map((seat, index) => (
          <li key={seat}>
            {seat} · {usedCombos[index]} / {availableCombos[index]} combos
            {sampling && ` · ${percent.format(retainedWeightFraction[index])} of original weight in selected combos`}
          </li>
        ))}
      </ul>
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
      {details}
    </div>
  );
}
