'use client';

import { useMemo, useState } from 'react';
import type { ReactNode } from 'react';
import {
  buildHandClassBreakdown,
  type FormattedCombo,
  SUIT_COLORS,
  SUIT_NAMES,
  SUIT_SYMBOLS,
} from '@/lib/combo-breakdown';
import { comboKey, type Card } from '@/lib/cards';
import type { ClassRow } from '@/lib/solver/strategy';
import { formatRangePercent } from '@/lib/solver/strategy-display';

export interface ComboInspectorProps {
  label: string;
  row?: ClassRow;
  rangeWeight?: number;
  board?: Card[];
  colors: Record<string, string>;
  showMetrics?: boolean;
  className?: string;
  deselected?: boolean;
  onSelectCombo?: (key: number) => void;
  selectedComboKey?: number;
  children?: ReactNode;
}

function formatPercent(fraction: number): string {
  if (fraction <= 0) return '0%';
  if (fraction >= 1) return '100%';
  const p = fraction * 100;
  if (p < 0.1) return '<0.1%';
  if (p > 99.9) return '>99.9%';
  return `${Math.round(p * 10) / 10}%`;
}

function ComboCard({
  rank,
  suit,
}: {
  rank: string;
  suit: number;
}) {
  return (
    <span
      className={`inline-flex items-center gap-0.5 font-semibold [-webkit-text-stroke:2px_rgb(var(--surface-2))] [paint-order:stroke_fill] ${SUIT_COLORS[suit].text}`}
    >
      {rank}
      <span>{SUIT_SYMBOLS[suit]}</span>
    </span>
  );
}

export function ComboInspector({
  label,
  row,
  rangeWeight,
  board = [],
  colors,
  showMetrics = false,
  className = '',
  deselected = false,
  onSelectCombo,
  selectedComboKey,
  children,
}: ComboInspectorProps) {
  const breakdown = useMemo(
    () => buildHandClassBreakdown(label, row, board),
    [label, row, board]
  );
  const [suitFilter, setSuitFilter] = useState<number | 'all'>('all');
  const filteredCombos = useMemo(() => {
    let list = breakdown.combos;
    if (!deselected && suitFilter !== 'all') {
      list = list.filter(
        (c) => c.card0Suit === suitFilter || c.card1Suit === suitFilter
      );
    }
    return list;
  }, [breakdown.combos, suitFilter, deselected]);

  return (
    <aside
      aria-label={`Combination details for ${breakdown.friendlyName}`}
      className={`min-w-0 text-fg ${className}`}
      data-solver-combo-inspector
      data-deselected={deselected}
    >
      <header className="flex flex-wrap items-baseline justify-between gap-2 border-b border-border pb-2">
        <h2 className="flex items-baseline gap-2 text-sm">
          <strong className="font-mono text-lg">{breakdown.label}</strong>
          <span className="text-muted">{breakdown.friendlyName}</span>
          {deselected && <span className="text-xs font-normal text-muted">Last viewed</span>}
        </h2>
        <div className="flex flex-wrap gap-x-3 text-xs text-muted">
          <span>
            {breakdown.activeCombos.toFixed(1)} / {breakdown.totalCombos} combos
            {breakdown.blockedCombos > 0 && ` · ${breakdown.blockedCombos} blocked`}
          </span>
          {rangeWeight !== undefined && (
            <span title="Average weight across unblocked combos. The heaviest combo at this decision has weight 100%.">
              Range weight {formatRangePercent(rangeWeight)}
            </span>
          )}
          {row?.posteriorWeight != null && (
            <span>{formatRangePercent(row.posteriorWeight)} of range</span>
          )}
        </div>
      </header>
      <div className="flex flex-wrap items-center justify-between gap-x-2 py-1">
        <div
          className="flex items-center"
          role="group"
          aria-label="Filter combinations by suit"
        >
          {(['all', 0, 1, 2, 3] as const).map((suit) => (
            <button
              key={suit}
              type="button"
              aria-label={
                suit === 'all' ? 'All suits' : `Filter by ${SUIT_NAMES[suit]}`
              }
              aria-pressed={!deselected && suitFilter === suit}
              disabled={deselected}
              onClick={() => setSuitFilter(suit)}
              className={`min-h-11 min-w-9 border-b-2 px-2 text-sm focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent ${!deselected && suitFilter === suit ? 'border-accent text-fg' : 'border-transparent text-muted hover:text-fg'}`}
            >
              {suit === 'all' ? 'All' : SUIT_SYMBOLS[suit]}
            </button>
          ))}
        </div>
      </div>
      {onSelectCombo && <p className="pb-2 text-xs text-muted">Select an exact combo for a decision check.</p>}
      <div
        className={`grid gap-1 ${breakdown.category === 'suited' ? 'grid-cols-2 lg:grid-cols-4' : breakdown.category === 'offsuit' ? 'grid-cols-3 xl:grid-cols-4' : 'grid-cols-3'}`}
        role="list"
        aria-label="Combinations"
      >
        {filteredCombos.map((combo) => {
          const key = comboKey(combo.card0, combo.card1);
          const select = !deselected && onSelectCombo && combo.hasData && !combo.isBlocked && combo.weight > 0
            ? () => onSelectCombo(key) : undefined;
          return <ComboSquare
            key={combo.key}
            combo={combo}
            colors={colors}
            showMetrics={showMetrics}
            onSelect={select}
            selected={key === selectedComboKey}
          />;
        })}
      </div>
      {filteredCombos.length === 0 && (
        <p className="py-4 text-xs text-muted">
          No combinations match this suit.
        </p>
      )}
      {children}
    </aside>
  );
}

function ComboSquare({
  combo,
  colors,
  showMetrics,
  onSelect,
  selected,
}: {
  combo: FormattedCombo;
  colors: Record<string, string>;
  showMetrics: boolean;
  onSelect?: () => void;
  selected?: boolean;
}) {
  const inactive = combo.isBlocked || combo.weight <= 0;
  const status = combo.isBlocked
    ? 'Blocked by board'
    : combo.weight <= 0
      ? 'Not in range'
      : null;
  const ev = combo.ev === null ? 'unavailable' : `${combo.ev >= 0 ? '+' : ''}${combo.ev.toFixed(2)}bb`;
  const hiddenFrequency = combo.hiddenActionFrequency ?? 0;
  // The fallback is a class average, not a suit-specific solve. Do not present
  // its placeholder equity as a measured combo result.
  const metrics = combo.hasData
    ? `EV ${ev}, equity ${combo.equity === null ? 'unavailable' : formatPercent(combo.equity)}, relative weight ${formatRangePercent(combo.weight)}`
    : 'Class average';
  const details = combo.actions.map((action) => `${action.action} ${formatPercent(action.freq)}`);
  if (hiddenFrequency > 0) details.push(`Other sizes ${formatPercent(hiddenFrequency)}`);
  details.push(metrics);
  if (combo.posteriorWeight != null) details.push(`${formatRangePercent(combo.posteriorWeight)} of range`);
  const description = `${combo.card0Rank} of ${SUIT_NAMES[combo.card0Suit]}, ${combo.card1Rank} of ${SUIT_NAMES[combo.card1Suit]}: ${status ?? details.join(', ')}`;
  const squareClass = 'relative flex aspect-square min-w-0 w-full flex-col bg-surface-2 text-left focus-visible:z-10 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent';

  const content = <>
      {!inactive && (
        <span
          className="pointer-events-none absolute inset-0 flex overflow-hidden"
          aria-hidden="true"
        >
          {combo.actions.filter((action) => action.freq > 0).map((action) => (
            <span
              key={action.action}
              className="shrink-0"
              style={{
                width: `${combo.weight * action.freq * 100}%`,
                background: colors[action.action],
              }}
            />
          ))}
          {hiddenFrequency > 0 && (
            <span className="solver-hidden-size-swatch shrink-0" style={{ width: `${combo.weight * hiddenFrequency * 100}%` }} />
          )}
        </span>
      )}
      <span className="relative flex flex-1 flex-col p-1.5 sm:p-2">
        <span className="flex w-fit flex-wrap items-center gap-1.5 text-xl leading-tight sm:text-2xl">
          <ComboCard
            rank={combo.card0Rank}
            suit={combo.card0Suit}
          />
          <ComboCard
            rank={combo.card1Rank}
            suit={combo.card1Suit}
          />
        </span>
        {status ? (
          <span className="mt-auto text-[11px] text-muted">{status}</span>
        ) : (
          <span className="mt-auto rounded-sm bg-surface-2/85 px-0.5 py-0.5 text-[11px] font-medium leading-snug text-fg sm:text-sm">
            {combo.actions.map((action) => (
              <span key={action.action} className="flex justify-between gap-1">
                <span className="truncate">
                  {action.action.replaceAll('%', '')}
                </span>
                <span className="tabular-nums">
                  {formatPercent(action.freq).replace('%', '')}
                </span>
              </span>
            ))}
            {combo.posteriorWeight != null && (
              <span className="block text-[10px] tabular-nums">
                {formatRangePercent(combo.posteriorWeight)} of range
              </span>
            )}
            {showMetrics && (
              <span className="mt-1 block border-t border-border pt-1 text-muted">
                {combo.hasData ? (
                  <>
                    <span className="block">EV {ev}</span>
                    <span>
                      EQ {combo.equity === null ? '—' : formatPercent(combo.equity).replace('%', '')} · Wt{' '}
                      {formatRangePercent(combo.weight).replace('%', '')}
                    </span>
                  </>
                ) : (
                  'Class average'
                )}
              </span>
            )}
          </span>
        )}
      </span>
  </>;

  return <div role="listitem" data-solver-combo-row data-combo-key={combo.key} title={description}
    tabIndex={onSelect ? undefined : 0} aria-label={onSelect ? undefined : description}
    className={onSelect ? 'min-w-0' : `${squareClass} ${inactive ? 'opacity-60' : ''}`}>
    {onSelect ? <button type="button" aria-label={`Select ${description}`} aria-pressed={selected} onClick={onSelect}
      className={`${squareClass} aria-pressed:z-10 aria-pressed:ring-2 aria-pressed:ring-accent`}>{content}</button> : content}
  </div>;
}
