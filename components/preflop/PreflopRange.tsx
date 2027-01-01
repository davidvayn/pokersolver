'use client';

import { useEffect, useMemo, useState, type ReactNode } from 'react';
import {
  HandMatrix,
  type StrategySegment,
} from '@/components/hand-matrix/HandMatrix';
import { cardRank, cardSuit, comboLabelToCombos, RANKS } from '@/lib/cards';
import { SUIT_SYMBOLS } from '@/lib/combo-breakdown';

export type ActionFrequency = { name: string; color: string; pct: number };

function referenceMix(segments: StrategySegment[]) {
  const used = segments.reduce((sum, segment) => sum + segment.fraction, 0);
  return 1 - used > 1e-6
    ? [
        ...segments,
        { color: 'rgb(var(--fold))', fraction: 1 - used, label: 'Fold' },
      ]
    : segments;
}

function probability(fraction: number) {
  const percentage = fraction * 100;
  if (percentage > 0 && percentage < 0.1) return '<0.1%';
  if (percentage > 99.9 && percentage < 100 - 1e-8) return '>99.9%';
  return `${Math.round(percentage * 10) / 10}%`;
}

function mixDescription(mix: StrategySegment[]) {
  return mix
    .map((segment) => `${segment.label} ${probability(segment.fraction)}`)
    .join(', ');
}

const NO_REACH = 'This hand is outside the range after earlier actions.';

function HandDetail({
  label,
  mix,
  reach,
}: {
  label: string;
  mix: StrategySegment[];
  reach?: number;
}) {
  const combos = comboLabelToCombos(label);
  const suitClasses = [
    'text-emerald-950',
    'text-blue-950',
    'text-red-950',
    'text-zinc-950',
  ];

  return (
    <section
      className="preflop-hand-detail"
      aria-label={`Combinations for ${label}`}
    >
      <div className="study-section-heading">
        <h2>{label}</h2>
        <span>{combos.length} combos</span>
      </div>
      <div role="status" aria-live="polite">
        <div className="preflop-hand-mix">
          {mix.map((segment, index) => (
            <span key={index}>
              <i style={{ background: segment.color }} aria-hidden="true" />
              {segment.label} <strong>{probability(segment.fraction)}</strong>
            </span>
          ))}
        </div>
        {reach !== undefined && (
          <p className="mt-2 text-sm text-muted">
            {reach === 0
              ? NO_REACH
              : `Earlier actions by this seat keep this hand ${probability(reach)} of the time.`}
          </p>
        )}
      </div>
      {mix.length > 0 && (
        <div className="preflop-combos">
          {combos.map((combo) => (
            <div
              key={combo.join('-')}
              className="preflop-combo"
              aria-label={`${combo.map((card) => `${RANKS[cardRank(card)]}${SUIT_SYMBOLS[cardSuit(card)]}`).join(' ')}: ${mixDescription(mix)}`}
            >
              <span className="absolute inset-0 flex" aria-hidden="true">
                {mix.map((segment, index) => (
                  <span
                    key={index}
                    style={{
                      width: `${segment.fraction * 100}%`,
                      background: segment.color,
                    }}
                  />
                ))}
              </span>
              {combo.map((card) => (
                <span
                  key={card}
                  className={`relative z-10 inline-flex gap-0.5 font-semibold ${suitClasses[cardSuit(card)]}`}
                >
                  {RANKS[cardRank(card)]}
                  <span>{SUIT_SYMBOLS[cardSuit(card)]}</span>
                </span>
              ))}
            </div>
          ))}
        </div>
      )}
    </section>
  );
}

export function PreflopRange({
  title,
  context,
  strategy,
  summary,
  resetKey,
  reach,
  children,
}: {
  title?: string;
  context?: string;
  strategy: Record<string, StrategySegment[]>;
  summary: ActionFrequency[];
  resetKey?: string;
  reach?: Readonly<Record<string, number>>;
  children?: ReactNode;
}) {
  const [pinned, setPinned] = useState<string | null>(null);
  const [hovered, setHovered] = useState('AKs');
  const label = pinned ?? hovered;
  useEffect(() => {
    setPinned(null);
    setHovered('AKs');
  }, [resetKey]);

  // Scale only the matrix fill. Frequencies in the details and accessible
  // descriptions remain conditional on reaching this preflop decision.
  const matrixStrategy = useMemo(() => {
    if (!reach) return strategy;
    const result: Record<string, StrategySegment[]> = {};
    for (const [hand, segments] of Object.entries(strategy)) {
      const weight = reach[hand];
      if (weight > 0) result[hand] = segments.map(segment => ({
        ...segment, fraction: weight * segment.fraction,
      }));
    }
    return result;
  }, [strategy, reach]);

  function mixFor(hand: string) {
    const segments = strategy[hand] ?? [];
    return reach ? segments : referenceMix(segments);
  }

  return (
    <>
      <section
        className="preflop-matrix-panel"
        aria-label="Range matrix"
        onKeyDown={(event) => {
          if (event.key === 'Escape') setPinned(null);
        }}
      >
        <div className="study-section-heading">
          <h2>{title ?? 'No range available'}</h2>
          {context && <span>{context}</span>}
        </div>
        <div
          className="preflop-legend"
          role="group"
          aria-label={
            reach ? 'Action frequencies at this decision' : 'Overall action frequency'
          }
        >
          {summary.map((item) => (
            <span key={item.name}>
              <i style={{ background: item.color }} aria-hidden="true" />
              {item.name}{' '}
              <strong>
                {reach ? probability(item.pct / 100) : `${Math.round(item.pct)}%`}
              </strong>
            </span>
          ))}
        </div>
        {title ? (
          <div className="preflop-matrix" data-preflop-matrix>
            <HandMatrix
              squareCells
              mode="display"
              weightedStrategy={!!reach}
              strategy={matrixStrategy}
              selectedLabel={pinned ?? undefined}
              onCellPreview={setHovered}
              cellDescription={(hand) => {
                if (!reach) return mixDescription(mixFor(hand));
                if (!reach[hand]) return NO_REACH;
                return `${mixDescription(mixFor(hand))}, range weight ${probability(reach[hand])}`;
              }}
              onCellClick={(hand) =>
                setPinned((current) => (current === hand ? null : hand))
              }
            />
          </div>
        ) : (
          <div className="study-empty">
            <h2>No chart for these seats</h2>
            <p>Choose another matchup.</p>
          </div>
        )}
      </section>
      <aside className="preflop-details">
        {title && (
          <HandDetail
            label={label}
            mix={mixFor(label)}
            reach={reach ? reach[label] ?? 0 : undefined}
          />
        )}
        {children}
      </aside>
    </>
  );
}
