'use client';

import { useCallback, useRef, useState } from 'react';
import { handClassLabel } from '@/lib/cards';

export interface StrategySegment {
  /** CSS background, e.g. 'rgb(var(--raise))' */
  color: string;
  /** Fraction of the cell width (square layout) or height this segment occupies. */
  fraction: number;
  label?: string;
}

export interface HandMatrixProps {
  mode: 'select' | 'display';
  /** select mode: weight 0..1 per hand-class label */
  weights?: Record<string, number>;
  onWeightsChange?: (next: Record<string, number>) => void;
  /** display mode: stacked strategy segments per hand-class label */
  strategy?: Record<string, StrategySegment[]>;
  /** Use high-contrast labels over both partial fills and empty background. */
  weightedStrategy?: boolean;
  /** optional per-cell numeric annotation shown small (e.g. EV or frequency) */
  annotation?: (label: string) => string | undefined;
  /** optional accessible/hover detail that is not rendered inside the cell */
  cellDescription?: (label: string) => string | undefined;
  onCellClick?: (label: string) => void;
  onCellPreview?: (label: string) => void;
  squareCells?: boolean;
  /** display mode: currently inspected hand class */
  selectedLabel?: string;
  selectionOutline?: boolean;
  className?: string;
}

const ACCENT = 'rgb(var(--call))';

export function HandMatrix({
  mode,
  weights = {},
  onWeightsChange,
  strategy = {},
  weightedStrategy = false,
  annotation,
  cellDescription,
  onCellClick,
  onCellPreview,
  squareCells = false,
  selectedLabel,
  selectionOutline = true,
  className,
}: HandMatrixProps) {
  const [painting, setPainting] = useState<null | number>(null); // target weight while dragging
  const draftRef = useRef<Record<string, number>>({});

  const applyPaint = useCallback(
    (label: string, value: number) => {
      draftRef.current[label] = value;
      onWeightsChange?.({ ...weights, ...draftRef.current });
    },
    [onWeightsChange, weights]
  );

  const handleDown = (label: string, e: React.MouseEvent) => {
    if (mode !== 'select') return;
    e.preventDefault();
    const current = weights[label] ?? 0;
    const target = current > 0 ? 0 : 1; // toggle
    draftRef.current = {};
    setPainting(target);
    applyPaint(label, target);
  };

  const handleEnter = (label: string) => {
    if (mode === 'select' && painting !== null) applyPaint(label, painting);
  };

  const handleKeyDown = (label: string, e: React.KeyboardEvent) => {
    if (mode !== 'select') return;
    if (e.key !== 'Enter' && e.key !== ' ') return;
    e.preventDefault();
    const current = weights[label] ?? 0;
    onWeightsChange?.({ ...weights, [label]: current > 0 ? 0 : 1 });
  };

  const endPaint = () => {
    if (painting !== null) {
      draftRef.current = {};
      setPainting(null);
    }
  };

  return (
    <div
      className={'select-none ' + (className ?? '')}
      style={squareCells ? { containerType: 'inline-size' } : undefined}
      onMouseLeave={endPaint}
      onMouseUp={endPaint}
    >
      <div
        className={`grid aspect-square w-full ${squareCells ? 'gap-px' : 'gap-[2px]'}`}
        style={{ gridTemplateColumns: 'repeat(13, minmax(0, 1fr))' }}
      >
        {Array.from({ length: 13 }).map((_, row) =>
          Array.from({ length: 13 }).map((__, col) => {
            const label = handClassLabel(row, col);
            const isPair = row === col;
            const w = weights[label] ?? 0;
            const segs = strategy[label];
            const isSelected = mode === 'display' && selectedLabel === label;
            const cellClass =
              'relative flex items-center justify-center overflow-hidden rounded-[3px] border text-[10px] font-medium leading-none transition-[border-color,box-shadow,background-color] focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent ' +
              (isPair ? 'border-border/80 ' : 'border-border/40 ') +
              (isSelected && selectionOutline
                ? 'z-10 ring-2 ring-accent ring-offset-1 ring-offset-surface '
                : '') +
              'bg-surface-2' +
              (squareCells ? ' !rounded-none !border-0' : '');
            const annotationText = annotation?.(label);
            const descriptionText = cellDescription?.(label);
            const title = [label, annotationText, descriptionText]
              .filter(Boolean)
              .join(' - ');
            const content = (
              <>
                {/* Fill layer */}
                {mode === 'select' ? (
                  <span
                    className="pointer-events-none absolute inset-0"
                    style={{
                      background: ACCENT,
                      opacity: w === 0 ? 0 : 0.25 + 0.6 * w,
                    }}
                  />
                ) : segs && segs.length ? (
                  <span
                    className={`pointer-events-none absolute inset-0 flex ${squareCells ? '' : 'flex-col-reverse'}`}
                    aria-hidden="true"
                  >
                    {segs.map((s, i) => (
                      <span
                        key={i}
                        className="shrink-0"
                        style={{
                          [squareCells ? 'width' : 'height']:
                            `${s.fraction * 100}%`,
                          background: s.color,
                        }}
                      />
                    ))}
                  </span>
                ) : null}

                <span
                  className={
                    'pointer-events-none relative z-10 ' +
                    (mode === 'display' && weightedStrategy && segs?.length
                      ? 'font-semibold text-fg [-webkit-text-stroke:2px_rgb(var(--surface-2))] [paint-order:stroke_fill]'
                      : mode === 'display' && segs?.length
                        ? squareCells
                          ? 'font-semibold text-black/90'
                          : 'bg-black/70 px-0.5 py-px text-white'
                        : w > 0.4
                          ? 'text-white/95'
                          : 'text-fg/80')
                  }
                  style={
                    squareCells
                      ? { fontSize: weightedStrategy ? 'clamp(9px, 3.2cqw, 18px)' : 'clamp(11px, 3cqw, 18px)' }
                      : undefined
                  }
                >
                  {label}
                </span>
                {annotationText && (
                  <span className={`pointer-events-none absolute bottom-[1px] right-[2px] z-10 text-[7px] ${weightedStrategy ? 'rounded-sm bg-surface-2/85 px-0.5 text-fg' : 'text-white/80 drop-shadow-[0_1px_1px_rgba(0,0,0,0.6)]'}`}>
                    {annotationText}
                  </span>
                )}
              </>
            );
            if (mode === 'display' && !onCellClick) {
              return (
                <div
                  key={label}
                  aria-label={title}
                  className={cellClass}
                  title={title}
                  style={{ minWidth: 0 }}
                >
                  {content}
                </div>
              );
            }
            return (
              <button
                key={label}
                type="button"
                onMouseDown={(event) => handleDown(label, event)}
                onMouseEnter={() => {
                  handleEnter(label);
                  onCellPreview?.(label);
                }}
                onFocus={() => onCellPreview?.(label)}
                onKeyDown={(event) => handleKeyDown(label, event)}
                onClick={
                  mode === 'display' ? () => onCellClick?.(label) : undefined
                }
                {...(mode === 'select'
                  ? { 'aria-pressed': w > 0 }
                  : { 'aria-pressed': isSelected })}
                aria-label={
                  mode === 'select'
                    ? `${label}${w > 0 ? ', selected' : ''}`
                    : title
                }
                className={cellClass}
                title={title}
                style={{ minWidth: 0 }}
              >
                {content}
              </button>
            );
          })
        )}
      </div>
    </div>
  );
}
