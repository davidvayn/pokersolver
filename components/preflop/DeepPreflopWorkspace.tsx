'use client';

import { useMemo, useState } from 'react';
import Link from 'next/link';
import { ArrowRight, ChevronDown } from 'lucide-react';
import type { StrategySegment } from '@/components/hand-matrix/HandMatrix';
import { Select } from '@/components/ui/Select';
import {
  DEEP_DECISIONS,
  deepPreflop,
  deepPreflopModel,
  type DeepAction,
  type DeepDecision,
  type DeepDepth,
  type DeepLine,
} from '@/lib/preflop/deep';
import { PreflopRange } from './PreflopRange';

const DECISION_DETAILS = {
  open: {
    label: 'First to act',
    raiseLabel: 'open',
    practice: { id: 'single', label: 'single-raised' },
  },
  vsOpen: {
    label: 'Facing an open',
    raiseLabel: '3-bet',
    practice: { id: 'single', label: 'single-raised' },
  },
  vsThreeBet: {
    label: 'Facing a 3-bet',
    raiseLabel: '4-bet',
    practice: { id: 'threeBet', label: '3-bet' },
  },
  vsFourBet: {
    label: 'Facing a 4-bet',
    raiseLabel: '5-bet',
    practice: { id: 'fourBet', label: '4-bet' },
  },
  vsFiveBet: {
    label: 'Facing a 5-bet',
    raiseLabel: 'all-in',
    practice: { id: 'fiveBet', label: '5-bet' },
  },
  vsJam: {
    label: 'Facing an all-in',
    raiseLabel: null,
    practice: null,
  },
} satisfies Record<
  DeepDecision,
  {
    label: string;
    raiseLabel: string | null;
    practice: { id: DeepLine; label: string } | null;
  }
>;

const ACTION_COLORS: Record<DeepAction, string> = {
  fold: 'rgb(var(--fold))',
  call: 'rgb(var(--call))',
  raise: 'rgb(var(--raise))',
};

function seatLabel(actor: 0 | 1) {
  return actor === 0 ? 'BTN / SB' : 'BB';
}

function actionLabel(
  action: DeepAction,
  raiseToBb: number | undefined,
  depth: DeepDepth
) {
  if (action === 'fold') return 'Fold';
  if (action === 'call') return 'Call';
  return raiseToBb === depth
    ? `All-in to ${depth} bb`
    : `Raise to ${raiseToBb} bb`;
}

export function DeepPreflopWorkspace() {
  const [depth, setDepth] = useState<DeepDepth>(100);
  const [decision, setDecision] = useState<DeepDecision>('open');
  const node = deepPreflop(depth, decision);
  const model = deepPreflopModel(depth);
  const { label, practice } = DECISION_DETAILS[decision];
  const history = DEEP_DECISIONS.slice(0, DEEP_DECISIONS.indexOf(decision)).map(
    (earlier) => `${deepPreflop(depth, earlier).raiseToBb} bb ${DECISION_DETAILS[earlier].raiseLabel}`
  );

  const { strategy, summary } = useMemo(() => {
    const actions = node.actions.map((action) => ({
      name: actionLabel(action, node.raiseToBb, depth),
      color: ACTION_COLORS[action],
    }));
    const strategy: Record<string, StrategySegment[]> = {};
    for (const [hand, frequencies] of Object.entries(node.frequencies)) {
      if (!node.reach[hand]) continue;
      strategy[hand] = actions.flatMap(({ name, color }, index) =>
        frequencies[index] > 0
          ? [{ color, label: name, fraction: frequencies[index] }]
          : []
      );
    }
    return {
      strategy,
      summary: actions.map((action, index) => ({
        ...action,
        pct: 100 * node.summary[index],
      })),
    };
  }, [depth, node]);

  return (
    <div className="preflop-layout">
      <section
        className="preflop-config grid gap-3 border-b border-border pb-3 lg:grid-cols-[minmax(0,26rem)_1fr] lg:items-end"
        aria-label="Heads-up range settings"
      >
        <div className="grid grid-cols-[7rem_minmax(0,1fr)] gap-3 sm:grid-cols-[8rem_minmax(0,18rem)]">
          <Select
            label="Stack"
            value={String(depth)}
            options={[
              { value: '100', label: '100 bb' },
              { value: '200', label: '200 bb' },
            ]}
            onChange={(value) => setDepth(value === '200' ? 200 : 100)}
          />
          <Select
            label="Situation"
            value={decision}
            options={DEEP_DECISIONS.map((option) => ({
              value: option,
              label: DECISION_DETAILS[option].label,
              description: seatLabel(deepPreflop(depth, option).actor),
            }))}
            onChange={(value) => setDecision(value as DeepDecision)}
          />
        </div>
        <p className="text-sm leading-5 text-muted lg:pb-1" data-preflop-rules>
          Approximate rake-free strategy with fixed preflop raise sizes and a learned three-street continuation.
        </p>
      </section>
      <PreflopRange
        title={`${seatLabel(node.actor)} · ${label}`}
        context={history.length > 0 ? history.join(' → ') : '0.5 / 1 bb blinds'}
        strategy={strategy}
        summary={summary}
        reach={node.reach}
      >
        {practice && (
          <Link
            href={`/practice/live?depth=${depth}&line=${practice.id}`}
            className="study-button-secondary w-fit focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent"
          >
            Practice a {practice.label} pot
            <ArrowRight className="h-4 w-4 shrink-0" aria-hidden="true" />
          </Link>
        )}
        <details className="study-disclosure">
          <summary>
            Model assumptions
            <ChevronDown className="h-4 w-4" aria-hidden="true" />
          </summary>
          <div>
            <ul>
              <li>The button can open to 2.5 bb or fold. Further raises go to 10 bb, 25 bb, 60 bb and all-in. Each stack depth is trained separately.</li>
              <li>Each pot type has a learned flop, turn and river strategy. It groups hands by blocker-aware strength, plus draws on the flop and turn. Each street has one geometric bet and one raise size, capped by the stack.</li>
              <li>Continuation training mixes 25% of the archived charts’ ranges with 75% from the first retraining pass. Only the offline trainer uses 5% uniform exploration. Solver and Practice use every unblocked combo with positive chart weight. Final preflop training keeps those postflop strategies fixed. All-in calls go to showdown.</li>
              <li>Holdout NashConv sums both seats’ best preflop response gains in this model. At {depth} bb it is {model.holdoutNashConvBbPerHand.toFixed(6)} bb per hand.</li>
              <li>Overall percentages are weighted by the hands that reach this decision, including card removal.</li>
              <li>The published policy rounds action frequencies below {100 * model.exportMinimumPositiveProbability}% to zero. Cell fill shows how often this seat reaches the decision with that hand. Colors split the fill by action.</li>
            </ul>
          </div>
        </details>
      </PreflopRange>
    </div>
  );
}
