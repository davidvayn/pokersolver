import {
  AlertTriangle,
  BarChart3,
  Check,
  ChevronDown,
  ClipboardList,
  Info,
  Settings2,
  Sparkles,
} from 'lucide-react';
import { cardToStr } from '@/lib/cards';
import { CashSettlementSummary } from '@/components/practice/CashSettlementSummary';
import { HOME_GAME_RULES } from '@/lib/cash-game-rules';
import { historicalGameIdentity } from '@/lib/practice-game-identity';
import type {
  OpponentModelSnapshot,
  PolicyManifest,
  PracticeDecisionRecord,
  PracticeHandRecord,
  PracticeSettings,
} from '@/lib/practice-types';
import { pushFoldDepths } from '@/lib/push-fold-policy';
import { Select } from '@/components/ui/Select';
import { summarizePracticeDecisions } from '@/lib/practice-stats';
import { policyValueComparison } from '@/lib/practice-grading';
import {
  DEFAULT_ONLINE_CASH_REFERENCE,
  REQUESTED_PRACTICE_STACK_DEPTHS_BB,
  practiceGameProfile,
} from '@/lib/practice-game-profiles';

export type RailTab = 'feedback' | 'history' | 'settings' | 'stats';

interface AnalystRailProps {
  idPrefix?: string;
  tab: RailTab;
  onTabChange: (tab: RailTab) => void;
  feedback: PracticeDecisionRecord | null;
  recentHands: PracticeHandRecord[];
  settings: PracticeSettings;
  pendingSettings: PracticeSettings | null;
  onSettingsChange: (settings: PracticeSettings) => void;
  fullDepths: number[];
  manifest: PolicyManifest | null;
  sessionDecisions: PracticeDecisionRecord[];
  historyWarning: string;
  opponentModel: OpponentModelSnapshot | null;
}

const TABS: Array<{ value: RailTab; label: string; icon: typeof Info }> = [
  { value: 'feedback', label: 'Feedback', icon: Sparkles },
  { value: 'history', label: 'History', icon: ClipboardList },
  { value: 'settings', label: 'Settings', icon: Settings2 },
  { value: 'stats', label: 'Stats', icon: BarChart3 },
];

function pct(value: number): string {
  const percentage = value * 100;
  if (percentage > 0 && percentage < 0.1) return '<0.1%';
  return `${percentage.toFixed(1).replace(/\.0$/, '')}%`;
}

function estimatedActionLoss(
  bestActionEvBb: number | null,
  actionEvBb: number | null
): number | null {
  if (bestActionEvBb === null || actionEvBb === null) return null;
  return Math.max(0, bestActionEvBb - actionEvBb);
}

function gradeStyle(grade: PracticeDecisionRecord['grade']): string {
  switch (grade) {
    case 'perfect':
      return 'border-emerald-500/35 bg-emerald-500/10 text-emerald-800 dark:text-emerald-200';
    case 'excellent':
      return 'border-cyan-500/35 bg-cyan-500/10 text-cyan-800 dark:text-cyan-200';
    case 'good':
      return 'border-blue-500/35 bg-blue-500/10 text-blue-800 dark:text-blue-200';
    case 'inaccuracy':
      return 'border-amber-500/35 bg-amber-500/10 text-amber-800 dark:text-amber-200';
    case 'mistake':
      return 'border-orange-500/35 bg-orange-500/10 text-orange-800 dark:text-orange-200';
    case 'blunder':
      return 'border-red-500/35 bg-red-500/10 text-red-800 dark:text-red-200';
  }
}

function gradeLabel(grade: PracticeDecisionRecord['grade']): string {
  return grade.charAt(0).toUpperCase() + grade.slice(1);
}

function FeedbackPanel({
  feedback,
}: {
  feedback: PracticeDecisionRecord | null;
}) {
  if (!feedback) {
    return (
      <div className="px-4 py-10 text-center">
        <Sparkles className="mx-auto h-5 w-5 text-accent" aria-hidden="true" />
        <p className="mt-3 text-sm font-medium">Your review appears here</p>
        <p className="mt-1 text-xs leading-5 text-muted">
          Choose an action to see the complete policy mix, action values, and
          confidence.
        </p>
      </div>
    );
  }
  const comparison = policyValueComparison(feedback.policyActions);
  const bestActions = feedback.policyActions.filter((action) => {
    const loss = estimatedActionLoss(comparison.bestEvBb, action.evBb);
    return loss !== null && loss <= 1e-9;
  });
  const bestActionLabel = bestActions.length
    ? bestActions.map((action) => action.label).join(' / ')
    : 'Unavailable';
  const chosenProbability =
    feedback.chosenActionProbability ??
    feedback.policyActions.find(
      (action) => action.id === feedback.chosenAction.id
    )?.probability ??
    0;
  const bestProbability =
    feedback.bestActionProbability ??
    Math.max(0, ...feedback.policyActions.map((action) => action.probability));
  const policyValueDisagreement = comparison.disagreement;
  const offered = new Set(
    feedback.offeredActionIds ??
      feedback.policyActions.map((action) => action.id)
  );
  return (
    <div className="space-y-5 p-4">
      {policyValueDisagreement && (
        <div role="status" className="rounded-md border border-amber-500/35 bg-amber-500/10 p-3 text-xs leading-5">
          <p className="font-semibold">Policy / EV disagreement</p>
          <p className="mt-1">A top-frequency action is {comparison.gapBb!.toFixed(3)}bb below the highest available EV estimate. This is a limitation of the approximate model, not proof that either ranking is optimal. The frequency grade measures policy matching only.</p>
          <p className="mt-1">For independently checked decisions, try <a className="underline focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent" href="/practice/spots">Solved spots</a>.</p>
        </div>
      )}
      <div className={`rounded-lg border p-4 ${gradeStyle(feedback.grade)}`}>
        <p className="text-[11px] font-semibold uppercase tracking-wide opacity-75">
          Frequency grade
        </p>
        <div className="mt-1 flex items-end justify-between gap-3">
          <p className="text-2xl font-bold">{gradeLabel(feedback.grade)}</p>
          <p className="font-mono text-sm font-semibold">
            {pct(chosenProbability)} / {pct(bestProbability)}
          </p>
        </div>
        <p className="mt-2 text-xs leading-5 opacity-80">
          You chose {feedback.chosenAction.label} at {pct(chosenProbability)}.
          The most-played action appears at {pct(bestProbability)}. This is a policy-match grade, not an EV or GTO guarantee.
        </p>
      </div>

      <div>
        <p className="text-xs font-semibold uppercase text-muted">Decision</p>
        <p className="mt-2 text-lg font-semibold">
          {feedback.chosenAction.label}
        </p>
        <p className="mt-1 font-mono text-xs text-muted">
          {feedback.handBucket} ·{' '}
          {feedback.position === 'button-small-blind' ? 'BTN / SB' : 'BB'}
        </p>
      </div>

      <div className="space-y-3">
        <div className="flex items-center justify-between gap-3 text-[11px] font-semibold uppercase tracking-wide text-muted">
          <span>Full policy mix</span>
          <span>Frozen frequency</span>
        </div>
        {feedback.policyActions.map((action) => {
          const loss = estimatedActionLoss(
            comparison.bestEvBb,
            action.evBb
          );
          const isBestEstimate = loss !== null && loss <= 1e-9;
          const isTopFrequency = action.probability >= bestProbability - 1e-9;
          return (
            <div key={action.id}>
              <div className="flex items-center justify-between gap-2 text-xs">
                <span className="flex flex-wrap items-center gap-1.5 font-medium">
                  {action.id === feedback.chosenAction.id && (
                    <Check
                      className="h-3.5 w-3.5 text-accent"
                      aria-hidden="true"
                    />
                  )}
                  {action.label}
                  {isTopFrequency && (
                    <span className="rounded-full bg-emerald-500/10 px-1.5 py-0.5 text-[10px] font-semibold text-emerald-700 dark:text-emerald-300">
                      Top frequency
                    </span>
                  )}
                  {isBestEstimate && (
                    <span className="rounded-full bg-accent/10 px-1.5 py-0.5 text-[10px] font-semibold text-accent">
                      Highest estimated EV
                    </span>
                  )}
                  {!offered.has(action.id) && (
                    <span className="rounded-full bg-surface-2 px-1.5 py-0.5 text-[10px] font-semibold text-muted">
                      Not offered
                    </span>
                  )}
                </span>
                <span className="font-mono">{pct(action.probability)}</span>
              </div>
              <div className="mt-1.5 h-1.5 overflow-hidden rounded-full bg-surface-2">
                <div
                  className="h-full rounded-full bg-accent"
                  style={{ width: `${action.probability * 100}%` }}
                />
              </div>
              <p className="mt-1 text-[11px] text-muted">
                {action.evBb === null
                  ? 'Action EV and estimated loss unavailable in this model version'
                  : `${action.evBb.toFixed(3)}bb EV${
                      action.standardErrorBb === null
                        ? ' · uncertainty unavailable'
                        : ` · sampling SE ${action.standardErrorBb.toFixed(3)}bb`
                    } · Estimated loss ${loss?.toFixed(3) ?? '—'}bb`}
              </p>
            </div>
          );
        })}
      </div>

      <div className="grid grid-cols-2 gap-x-2 gap-y-4 border-t border-border pt-4 text-xs">
        <div className="col-span-2">
          <p className="text-muted">Best action by estimated EV</p>
          <p className="mt-1 font-semibold">{bestActionLabel}</p>
        </div>
        <div>
          <p className="text-muted">Your policy frequency</p>
          <p className="mt-1 font-mono font-semibold">
            {pct(chosenProbability)}
          </p>
        </div>
        <div>
          <p className="text-muted">Top policy frequency</p>
          <p className="mt-1 font-mono font-semibold">{pct(bestProbability)}</p>
        </div>
        <div>
          <p className="text-muted">Your estimated EV loss</p>
          <p className="mt-1 font-mono font-semibold">
            {feedback.evLossBb === null
              ? 'Not graded'
              : `${feedback.evLossBb.toFixed(3)}bb`}
          </p>
        </div>
        <div>
          <p className="text-muted">Response</p>
          <p className="mt-1 font-mono font-semibold">
            {(feedback.responseMs / 1000).toFixed(1)}s
          </p>
        </div>
      </div>

      <details className="rounded-md border border-border bg-surface-2 px-3 text-xs">
        <summary className="flex min-h-11 cursor-pointer items-center font-semibold focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent">
          How frequency grades work
        </summary>
        <p className="pb-3 leading-5 text-muted">
          Perfect means matching the highest-frequency action, not necessarily the highest EV. A converged equilibrium can mix actions with equal EV; finite training and approximate continuation values can disagree. Other actions are Excellent
          at 80%, Good at 50%, Inaccuracy at 25%, or Mistake at 10% of the top
          action&apos;s frequency. Actions at 1% or less, below 10% of the top
          frequency, or absent from the policy are Blunders. EV loss remains a
          separate estimate below.
        </p>
      </details>

      {(feedback.lowConfidence || feedback.policyActions.some(a => a.confidence !== 'high')) && (
        <div className="flex gap-2 rounded-md border border-amber-500/35 bg-amber-500/10 p-3 text-xs leading-5">
          <AlertTriangle
            className="mt-0.5 h-4 w-4 shrink-0 text-amber-600 dark:text-amber-300"
            aria-hidden="true"
          />
          <p>
            {feedback.confidence === 'unavailable'
              ? 'This model version does not contain a usable EV estimate. The frequency grade is still available.'
              : 'EVs are approximate. Sampling SE measures chance-sampling noise only; it does not include continuation-model bias or prove the policy is optimal. Treat EV ordering and loss as diagnostic, not a second grade.'}
          </p>
        </div>
      )}

      {feedback.opponentModel && (
        <div className="rounded-md border border-border bg-surface-2 p-3 text-xs leading-5">
          <p className="font-semibold">Opponent adaptation for this hand</p>
          <p className="mt-1 text-muted">
            {feedback.opponentModel.observations} local observations · response
            weight {pct(feedback.opponentModel.responseWeight)} · confidence{' '}
            {pct(feedback.opponentModel.confidence)}
          </p>
          <p className="mt-1 text-muted">
            Your decision was graded against the frozen baseline.
          </p>
        </div>
      )}
    </div>
  );
}

function SettingsPanel({
  settings,
  pendingSettings,
  onSettingsChange,
  fullDepths,
}: Pick<
  AnalystRailProps,
  'settings' | 'pendingSettings' | 'onSettingsChange' | 'fullDepths'
>) {
  const shown = pendingSettings ?? settings;
  const patch = (next: Partial<PracticeSettings>) =>
    onSettingsChange({ ...shown, ...next });
  const depths = shown.mode === 'push-fold' ? pushFoldDepths() : fullDepths;
  return (
    <div className="practice-settings">
      {pendingSettings && (
        <p className="text-sm text-accent" role="status">
          Changes apply after this hand.
        </p>
      )}
      <div>
        <Select
          label="Game profile"
          value={shown.gameProfileId ?? HOME_GAME_RULES.id}
          onChange={(gameProfileId) => patch({ gameProfileId })}
          options={[
            { value: HOME_GAME_RULES.id, label: 'Home game · No rake' },
            {
              value: DEFAULT_ONLINE_CASH_REFERENCE.id,
              label: `${DEFAULT_ONLINE_CASH_REFERENCE.label} · Raked · Not available`,
              disabled: true,
            },
          ]}
        />
        <p className="mt-2 text-sm text-muted">
          The installed policies and EV estimates assume rake-free play.
        </p>
        <details className="study-disclosure mt-3">
          <summary>Rake & model availability</summary>
          <div className="space-y-3">
            <p>{DEFAULT_ONLINE_CASH_REFERENCE.label} · Raked · Not available</p>
            <p>
              USD $0.10/$0.25 blinds ·{' '}
              {DEFAULT_ONLINE_CASH_REFERENCE.rake.rateBasisPoints / 100}% rake ·
              ${(DEFAULT_ONLINE_CASH_REFERENCE.rake.capCents / 100).toFixed(2)}{' '}
              cap (
              {DEFAULT_ONLINE_CASH_REFERENCE.rake.capCents /
                DEFAULT_ONLINE_CASH_REFERENCE.bigBlindCents}
              bb). No rake when the hand ends before the flop. No qualified
              rake-aware models are installed yet.
            </p>
            <p>
              NL20 is not listed in this USD schedule; NL25 is the published
              reference, not an exact NL20 match.{' '}
              <a
                href={DEFAULT_ONLINE_CASH_REFERENCE.sourceUrl}
                target="_blank"
                rel="noreferrer"
                className="underline underline-offset-2 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent"
              >
                Published rake rules
              </a>
            </p>
            <p>
              Planned stacks:{' '}
              {REQUESTED_PRACTICE_STACK_DEPTHS_BB.map(
                (depth) => `${depth.toLocaleString('en-US')}bb`
              ).join(', ')}
              . These are training targets, not available models or the
              room&apos;s buy-in limits.
            </p>
          </div>
        </details>
      </div>
      <fieldset>
        <legend>Mode</legend>
        <div className="mt-2 grid grid-cols-2 gap-2">
          {(
            [
              ['full-hand', 'Full hand'],
              ['preflop', 'Preflop'],
              ['postflop', 'Postflop'],
              ['push-fold', 'Push/fold'],
            ] as const
          ).map(([value, label]) => (
            <button
              key={value}
              type="button"
              aria-pressed={shown.mode === value}
              onClick={() => patch({ mode: value })}
              className={`min-h-11 border-b-2 px-2 font-medium focus-visible:ring-2 focus-visible:ring-accent ${shown.mode === value ? 'border-accent text-fg' : 'border-transparent text-muted'}`}
            >
              {label}
            </button>
          ))}
        </div>
      </fieldset>
      <Select
        label="Effective stack"
        value={String(
          shown.mode === 'push-fold' ? shown.pushFoldDepthBb : shown.depthBb
        )}
        options={
          depths.length
            ? depths.map((depth) => ({
                value: String(depth),
                label: `${depth} bb`,
              }))
            : [{ value: '20', label: 'No validated depth' }]
        }
        disabled={!depths.length}
        onChange={(value) =>
          shown.mode === 'push-fold'
            ? patch({
                pushFoldDepthBb: Number(
                  value
                ) as PracticeSettings['pushFoldDepthBb'],
              })
            : patch({ depthBb: Number(value) as PracticeSettings['depthBb'] })
        }
      />
      {!depths.length && (
        <p className="text-sm text-muted">
          Stack depths stay hidden until matching trained policies pass their
          activation gates.
        </p>
      )}
      {shown.mode !== 'push-fold' && fullDepths.length > 0 && (
        <p className="text-sm text-muted">
          Only installed model depths are available. Changing the stack does not
          reuse a policy trained for a different depth.
        </p>
      )}
      {shown.mode === 'postflop' && (
        <fieldset>
          <legend>Streets</legend>
          <div className="mt-2 flex gap-3">
            {(['flop', 'turn', 'river'] as const).map((street) => (
              <button
                key={street}
                type="button"
                aria-pressed={shown.postflopStreets.includes(street)}
                onClick={() => {
                  const next = shown.postflopStreets.includes(street)
                    ? shown.postflopStreets.filter((item) => item !== street)
                    : [...shown.postflopStreets, street];
                  if (next.length) patch({ postflopStreets: next });
                }}
                className="min-h-11 border-b-2 border-transparent px-2 capitalize aria-pressed:border-accent"
              >
                {street}
              </button>
            ))}
          </div>
        </fieldset>
      )}
      <Select
        label="Hero seat"
        value={shown.heroSeat}
        onChange={(value) =>
          patch({ heroSeat: value as PracticeSettings['heroSeat'] })
        }
        options={[
          { value: 'alternate', label: 'Alternate' },
          { value: 'button-small-blind', label: 'BTN / SB' },
          { value: 'big-blind', label: 'Big blind' },
        ]}
      />
      {shown.mode !== 'push-fold' && (
        <div>
          <Select
            label="Opponent policy"
            value={shown.opponentStyle}
            onChange={(value) =>
              patch({
                opponentStyle: value as PracticeSettings['opponentStyle'],
              })
            }
            options={[
              {
                value: 'adaptive-exploitative',
                label: 'Adaptive',
                description: 'Uses capped local history',
              },
              { value: 'baseline', label: 'Frozen baseline' },
            ]}
          />
          <p className="mt-2 text-sm text-muted">
            Grades always use the frozen baseline.
          </p>
        </div>
      )}
      <Select
        label="Decision goal"
        value={String(shown.decisionGoal)}
        onChange={(value) =>
          patch({
            decisionGoal:
              value === 'continuous'
                ? 'continuous'
                : (Number(value) as 25 | 50 | 100),
          })
        }
        options={[
          { value: 'continuous', label: 'Continuous' },
          ...[25, 50, 100].map((goal) => ({
            value: String(goal),
            label: `${goal} decisions`,
          })),
        ]}
      />
    </div>
  );
}

function HistoryPanel({ recentHands }: { recentHands: PracticeHandRecord[] }) {
  if (recentHands.length === 0) {
    return (
      <p className="px-4 py-10 text-center text-sm text-muted">
        No hands in the new practice history yet.
      </p>
    );
  }
  return (
    <ol className="divide-y divide-border">
      {recentHands.slice(0, 20).map((hand) => (
        <li key={hand.id} className="p-4">
          <div className="flex items-start justify-between gap-3">
            <div>
              <p className="text-sm font-semibold capitalize">
                {hand.mode.replace('-', ' ')}
              </p>
              <p className="mt-1 text-sm text-muted">
                {practiceGameProfile(
                  historicalGameIdentity(hand).profileId ?? ''
                )?.label ?? 'Unresolved legacy game'}
              </p>
              <p className="mt-1 font-mono text-xs text-muted">
                {hand.heroCards.map(cardToStr).join(' ')} · {hand.depthBb}bb
              </p>
            </div>
            <span className="text-xs text-muted">
              {hand.decisions.length} decision
              {hand.decisions.length === 1 ? '' : 's'}
            </span>
          </div>
          <p className="mt-2 text-xs text-muted">
            {hand.result.winner === 'split'
              ? 'Split pot'
              : hand.result.winner === hand.hero
                ? `Won ${hand.result.potBb.toFixed(1)}bb pot`
                : hand.result.winner
                  ? `Lost ${hand.result.potBb.toFixed(1)}bb pot`
                  : 'Round complete'}
          </p>
          {hand.cashLedger && hand.result.cashSettlement && (
            <div className="mt-3">
              <CashSettlementSummary
                settlement={hand.result.cashSettlement}
                rules={hand.cashLedger.rules}
              />
            </div>
          )}
          {hand.opponentModel && (
            <p className="mt-1 text-xs text-muted">
              Opponent response {pct(hand.opponentModel.responseWeight)} from{' '}
              {hand.opponentModel.observations} local observations
            </p>
          )}
        </li>
      ))}
    </ol>
  );
}

function StatsPanel({ decisions }: { decisions: PracticeDecisionRecord[] }) {
  const stats = summarizePracticeDecisions(decisions);
  return (
    <div className="p-4">
      <div className="grid grid-cols-2 gap-px overflow-hidden rounded-md border border-border bg-border">
        {[
          ['Decisions', String(stats.decisions)],
          ['Strong decisions', pct(stats.strongDecisionPercentage)],
          [
            'Avg EV loss',
            stats.averageEvLossBb === null
              ? '—'
              : `${stats.averageEvLossBb.toFixed(3)}bb`,
          ],
          [
            'Average response',
            stats.averageResponseMs
              ? `${(stats.averageResponseMs / 1_000).toFixed(1)}s`
              : '—',
          ],
        ].map(([label, value]) => (
          <div key={label} className="bg-surface p-3">
            <p className="text-[11px] text-muted">{label}</p>
            <p className="mt-1 font-mono text-base font-semibold">{value}</p>
          </div>
        ))}
      </div>
      <p className="mt-3 font-mono text-[11px] text-muted">
        {stats.gradedDecisions}/{stats.decisions} EV graded ·{' '}
        {pct(stats.lowConfidencePercentage)} low confidence
      </p>
      <p className="mt-4 text-xs leading-5 text-muted">
        Goals finish the current hand before showing a summary. Continuing keeps
        this table and run intact.
      </p>
    </div>
  );
}

export function AnalystRail({
  idPrefix = 'rail',
  tab,
  onTabChange,
  feedback,
  recentHands,
  settings,
  pendingSettings,
  onSettingsChange,
  fullDepths,
  manifest,
  sessionDecisions,
  historyWarning,
  opponentModel,
}: AnalystRailProps) {
  return (
    <aside
      className="study-analyst overflow-hidden rounded-lg border border-border bg-surface shadow-sm"
      aria-label="Table analyst"
    >
      <div
        className="grid grid-cols-4 border-b border-border"
        role="tablist"
        aria-label="Analyst panels"
      >
        {TABS.map(({ value, label, icon: Icon }) => (
          <button
            key={value}
            type="button"
            role="tab"
            id={`${idPrefix}-${value}-tab`}
            aria-selected={tab === value}
            tabIndex={tab === value ? 0 : -1}
            aria-controls={`${idPrefix}-${value}`}
            onClick={() => onTabChange(value)}
            onKeyDown={(event) => {
              const index = TABS.findIndex((item) => item.value === value);
              const next =
                event.key === 'ArrowRight'
                  ? (index + 1) % TABS.length
                  : event.key === 'ArrowLeft'
                    ? (index + TABS.length - 1) % TABS.length
                    : event.key === 'Home'
                      ? 0
                      : event.key === 'End'
                        ? TABS.length - 1
                        : -1;
              if (next < 0) return;
              event.preventDefault();
              onTabChange(TABS[next].value);
              event.currentTarget.parentElement
                ?.querySelectorAll<HTMLButtonElement>('[role="tab"]')
                [next]?.focus();
            }}
            className={`min-h-14 px-1 text-[10px] font-semibold focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-inset focus-visible:ring-accent ${tab === value ? 'bg-surface-2 text-fg' : 'text-muted hover:text-fg'}`}
          >
            <Icon className="mx-auto mb-1 h-4 w-4" aria-hidden="true" />
            {label}
          </button>
        ))}
      </div>

      <div
        id={`${idPrefix}-${tab}`}
        role="tabpanel"
        aria-labelledby={`${idPrefix}-${tab}-tab`}
        className="max-h-[min(680px,70vh)] overflow-y-auto"
      >
        {historyWarning && (
          <p className="border-b border-amber-500/30 bg-amber-500/10 px-4 py-2 text-xs">
            {historyWarning}
          </p>
        )}
        {tab === 'feedback' && <FeedbackPanel feedback={feedback} />}
        {tab === 'history' && <HistoryPanel recentHands={recentHands} />}
        {tab === 'settings' && (
          <>
            <SettingsPanel
              settings={settings}
              pendingSettings={pendingSettings}
              onSettingsChange={onSettingsChange}
              fullDepths={fullDepths}
            />
            {opponentModel &&
              manifest?.runtime?.kind === 'neural-deep-cfr-v1' && (
                <div className="border-t border-border p-4 text-xs leading-5">
                  <p className="font-semibold">Local opponent evidence</p>
                  <p className="mt-1 text-muted">
                    {opponentModel.observations} observations ·{' '}
                    {opponentModel.stableEvidence} stable · confidence{' '}
                    {pct(opponentModel.confidence)}
                  </p>
                  <p className="mt-1 text-muted">
                    Current response weight {pct(opponentModel.responseWeight)}{' '}
                    (cap {pct(opponentModel.maximumResponseWeight)}). No hand
                    data leaves this browser.
                  </p>
                </div>
              )}
          </>
        )}
        {tab === 'stats' && <StatsPanel decisions={sessionDecisions} />}
      </div>

      {manifest && (
        <details className="group border-t border-border p-4 text-xs">
          <summary className="flex min-h-11 cursor-pointer items-center justify-between rounded-lg px-2.5 py-1.5 -mx-2.5 transition-colors hover:bg-muted/10 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent select-none list-none [&::-webkit-details-marker]:hidden">
            <div className="flex items-center gap-2">
              <Info className="h-4 w-4 text-muted shrink-0 group-hover:text-foreground transition-colors" />
              <div className="text-left">
                <span className="font-semibold text-foreground block leading-4">
                  Model & assumptions
                </span>
                <span className="text-[11px] text-muted block group-open:hidden">
                  Click to view model details
                </span>
              </div>
            </div>
            <div className="flex items-center gap-1 text-muted group-hover:text-foreground transition-colors">
              <span className="text-[11px] font-medium hidden group-open:inline">
                Hide
              </span>
              <ChevronDown className="h-4 w-4 transition-transform duration-200 group-open:rotate-180" />
            </div>
          </summary>
          <div className="mt-3 space-y-2.5 leading-relaxed text-muted border-t border-border/50 pt-3">
            {manifest.subtype === 'push-fold' ? (
              <>
                <p>
                  Built on{' '}
                  <strong className="text-foreground">{manifest.label}</strong>{' '}
                  (
                  <code className="text-[11px] text-foreground">
                    {manifest.version}
                  </code>
                  ), this drill simulates heads-up push/fold spots across{' '}
                  {manifest.depthsBb.join(', ')}bb stack depths (
                  {manifest.abstraction.blindsBb.join('/')}bb blinds, no rake).
                  Decisions are evaluated across 169 preflop hand classes with
                  exact-card removal.
                </p>
                <p>
                  Strategy frequencies and action EVs derive from deterministic
                  Monte Carlo showdown equity against the validated push/fold
                  corpus. Call-decision uncertainties carry conservative
                  standard-error bounds and are graded accordingly.
                </p>
              </>
            ) : (
              <>
                <p>
                  Built on{' '}
                  <strong className="text-foreground">{manifest.label}</strong>{' '}
                  (
                  <code className="text-[11px] text-foreground">
                    {manifest.version}
                  </code>
                  ), this table plays heads-up Hold&apos;em at{' '}
                  {manifest.abstraction.blindsBb.join('/')}bb blinds with zero
                  rake and complete public action recall. Preflop uses pinned
                  discrete sizing ({manifest.abstraction.actionSizing}) with
                  exact card removal, while postflop decisions are dynamically
                  resolved from public belief states using{' '}
                  {manifest.runtime?.kind === 'rust-continual-resolver-v1'
                    ? 'the server-side Rust continual resolver'
                    : manifest.runtime?.kind === 'neural-deep-cfr-v1'
                      ? 'a deep CFR neural network'
                      : 'the pinned strategy engine'}
                  . The engine fails closed: if weights are unavailable or
                  resolving fails, the table pauses rather than scoring a
                  fabricated fallback.
                </p>
                <p>
                  Strategy reflects consensus validation across two independent
                  training seeds
                  {manifest.validation.primaryActionAgreement
                    ? ` (${(manifest.validation.primaryActionAgreement * 100).toFixed(1)}% primary agreement`
                    : ''}
                  {manifest.validation.crossSeedFrequencyMae
                    ? `, ${(manifest.validation.crossSeedFrequencyMae * 100).toFixed(1)}% MAE`
                    : ''}
                  {manifest.validation.policyCoverage
                    ? `, ${(manifest.validation.policyCoverage * 100).toFixed(1)}% coverage)`
                    : ')'}
                  .{' '}
                  {manifest.validation.exploitabilityGateDeferred
                    ? 'Full-game exploitability certification is deferred; this model is an experimental benchmark rather than certified Approximate GTO.'
                    : manifest.validation.exploitabilityEstimateBb !== undefined
                      ? `Estimated exploitability is ${manifest.validation.exploitabilityEstimateBb.toFixed(3)}bb/hand.`
                      : ''}{' '}
                  Action EVs carry conservative standard-error bounds, and
                  opponent adaptations stay strictly local to your browser.
                </p>
              </>
            )}
          </div>
        </details>
      )}
    </aside>
  );
}
