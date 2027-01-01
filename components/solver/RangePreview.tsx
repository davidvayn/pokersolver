import { memo } from 'react';
import { HandMatrix, type StrategySegment } from '@/components/hand-matrix/HandMatrix';
import { comboKey, comboLabelToCombos, handClassLabel } from '@/lib/cards';
import type { PostflopGameSpec } from '@/lib/postflop/types';

const classes = Array.from({ length: 169 }, (_, i) => {
  const label = handClassLabel(Math.floor(i / 13), i % 13);
  return { label, combos: comboLabelToCombos(label) };
});
const weightFormat = new Intl.NumberFormat('en', { maximumSignificantDigits: 4 });

function formatWeight(weight: number): string {
  return weight > 0 && weight < 0.0001 ? Number(weight.toPrecision(4)).toExponential() : weightFormat.format(weight);
}

/** Editor-only visualisation of the literal range inputs after board blockers.
 * A partial cell is the average weight across its remaining exact combos. */
export const RangePreview = memo(function RangePreview({ game }: { game: PostflopGameSpec }) {
  const board = new Set(game.board);
  return (
    <section aria-label="Starting range preview" className="mx-auto grid max-w-[1160px] gap-4 sm:grid-cols-2 lg:gap-8">
      {game.ranges.map((range, seat) => {
        const weights = new Map(range.map((row) => [row.comboKey, row.weight]));
        const color = seat === 0 ? 'rgb(var(--accent) / 0.45)' : 'rgb(var(--check) / 0.45)';
        const strategy: Record<string, StrategySegment[]> = {};
        const descriptions: Record<string, string> = {};
        let count = 0,
          total = 0;
        for (const { label, combos } of classes) {
          let available = 0,
            mass = 0;
          for (const [a, b] of combos) {
            if (board.has(a) || board.has(b)) continue;
            available++;
            const weight = weights.get(comboKey(a, b)) ?? 0;
            if (weight > 0) count++;
            mass += weight;
          }
          total += mass;
          descriptions[label] = available ? `${formatWeight(mass)} of ${available} weighted combos` : 'Blocked';
          if (mass > 0) {
            strategy[label] = [{ color, fraction: mass / available }];
          }
        }
        return (
          <figure key={seat} className="min-w-0">
            <figcaption className="mb-2 flex flex-wrap items-center justify-between gap-1 text-sm">
              <span className="inline-flex items-center gap-2 font-semibold">
                <span aria-hidden="true" className="size-2.5 rounded-sm" style={{ background: color }} />
                {seat === 0 ? 'OOP' : 'IP'} range
              </span>
              <span className="tabular-nums text-muted">
                {count} {count === 1 ? 'combo' : 'combos'} · {formatWeight(total)} weighted
              </span>
            </figcaption>
            <HandMatrix mode="display" squareCells weightedStrategy strategy={strategy} cellDescription={(label) => descriptions[label]} />
          </figure>
        );
      })}
    </section>
  );
});
