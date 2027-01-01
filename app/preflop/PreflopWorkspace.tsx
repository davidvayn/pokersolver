'use client';

import { useState } from 'react';
import { ChevronDown } from 'lucide-react';
import type { StrategySegment } from '@/components/hand-matrix/HandMatrix';
import {
  PreflopRange,
  type ActionFrequency,
} from '@/components/preflop/PreflopRange';
import { Select } from '@/components/ui/Select';
import { openingSizeLabel, type PreflopScenario } from '@/data/preflop/catalog';
import type { PreflopChart } from '@/data/preflop/ranges';
import {
  positionLabelForSeats,
  TABLE_FORMATS,
  type Position,
  type TableFormat,
} from '@/lib/positions';

export interface PreflopWorkspaceProps {
  format: TableFormat;
  hero: Position;
  villain: Position;
  scenarios: PreflopScenario[];
  scenario?: PreflopScenario;
  available: readonly PreflopChart[];
  active?: PreflopChart;
  strategy: Record<string, StrategySegment[]>;
  summary: ActionFrequency[];
  onFormat: (format: TableFormat) => void;
  onMatchup: (hero: Position, villain: Position) => void;
  onScenario: (id: string) => void;
  onChart: (id: string) => void;
}

export function PreflopWorkspace(props: PreflopWorkspaceProps) {
  const { format, hero, villain, active, scenario, strategy, summary } = props;
  const [settingsOpen, setSettingsOpen] = useState(false);
  const charts = props.available.filter(
    (chart) =>
      chart.hero === hero && (chart.category === 'RFI' || chart.vs === villain)
  );
  const positions = format.positions.map((position) => ({
    value: position,
    label: positionLabelForSeats(position, format.seats),
  }));

  return (
    <div className="preflop-layout">
      <section className="preflop-config" aria-label="Range settings">
        <button
          type="button"
          className="preflop-config-toggle"
          aria-label="Configure range"
          aria-expanded={settingsOpen}
          aria-controls="preflop-controls"
          onClick={() => setSettingsOpen(!settingsOpen)}
        >
          <span>
            {positionLabelForSeats(hero, format.seats)} vs{' '}
            {positionLabelForSeats(villain, format.seats)}
          </span>
          <span className="inline-flex items-center gap-2">
            Configure <ChevronDown className="h-4 w-4" aria-hidden="true" />
          </span>
        </button>
        <div
          id="preflop-controls"
          className="preflop-controls"
          data-open={settingsOpen}
        >
          <Select
            label="Table"
            value={String(format.seats)}
            options={TABLE_FORMATS.map((option) => ({
              value: String(option.seats),
              label: option.label,
            }))}
            onChange={(value) => {
              const next = TABLE_FORMATS.find(
                (option) => String(option.seats) === value
              );
              if (next) props.onFormat(next);
            }}
          />
          <Select
            label="Stack"
            value={scenario?.id ?? ''}
            options={props.scenarios.map((option) => ({
              value: option.id,
              label: `${option.effectiveStackBb} bb`,
              description: openingSizeLabel(option.openingSize),
            }))}
            onChange={props.onScenario}
          />
          <Select
            label="Hero"
            value={hero}
            options={positions}
            onChange={(value) =>
              props.onMatchup(
                value as Position,
                value === villain
                  ? format.positions.find((position) => position !== value)!
                  : villain
              )
            }
          />
          <Select
            label="Opponent"
            value={villain}
            options={positions.map((option) => ({
              ...option,
              disabled: option.value === hero,
            }))}
            onChange={(value) => props.onMatchup(hero, value as Position)}
          />
          <Select
            label="Situation"
            value={active?.id ?? ''}
            options={charts.map((chart) => ({
              value: chart.id,
              label:
                chart.category === 'RFI'
                  ? 'Open raise'
                  : chart.category === 'vs-RFI'
                    ? 'Facing a raise'
                    : chart.title,
            }))}
            onChange={props.onChart}
          />
        </div>
      </section>
      <PreflopRange
        resetKey={active?.id}
        title={active?.title}
        context={scenario && openingSizeLabel(scenario.openingSize)}
        strategy={strategy}
        summary={summary}
      >
        {scenario && (
          <p className="text-sm leading-5 text-muted" data-preflop-rules>
            {scenario.provenance.source === 'offline-solver'
              ? 'Home game · Rake-free push/fold charts. Not an NL25-trained policy.'
              : 'Curated reference · Rake assumptions not verified. Not an NL25-trained policy.'}{' '}
            Online practice settings do not change these charts.
          </p>
        )}
        <section
          className="preflop-seat-ranges"
          aria-label="Opening ranges by seat"
        >
          <div className="study-section-heading">
            <h2>Opening ranges</h2>
            <span>{format.label}</span>
          </div>
          <div>
            {format.positions.map((position) => (
              <button
                type="button"
                key={position}
                aria-pressed={hero === position && active?.category === 'RFI'}
                onClick={() => {
                  const chart = props.available.find(
                    (entry) =>
                      entry.hero === position && entry.category === 'RFI'
                  );
                  if (chart) {
                    props.onMatchup(
                      position,
                      position === villain
                        ? format.positions.find((seat) => seat !== position)!
                        : villain
                    );
                    props.onChart(chart.id);
                  }
                }}
                disabled={
                  !props.available.some(
                    (entry) =>
                      entry.hero === position && entry.category === 'RFI'
                  )
                }
              >
                {positionLabelForSeats(position, format.seats)}
              </button>
            ))}
          </div>
        </section>
        {scenario && (
          <details className="study-disclosure">
            <summary>
              Model · {scenario.provenance.status}
              <ChevronDown className="h-4 w-4" aria-hidden="true" />
            </summary>
            <div>
              <p>{scenario.provenance.model}</p>
              <ul>
                {scenario.provenance.assumptions.map((assumption) => (
                  <li key={assumption}>{assumption}</li>
                ))}
              </ul>
            </div>
          </details>
        )}
      </PreflopRange>
    </div>
  );
}
