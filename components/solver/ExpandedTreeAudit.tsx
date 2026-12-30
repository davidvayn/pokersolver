import type { StudyState } from '@/lib/postflop/session';
import { pathEventLabel, streetCards, streetName } from '@/lib/postflop/study';

type AuditState = Pick<StudyState, 'street' | 'phase' | 'options' | 'audit' | 'previousAudit' | 'auditAdditions' | 'auditUnverified' | 'auditCancelling' | 'recommendation' | 'recommendationOpportunity' | 'recommendationReason' | 'riverTrials' | 'replayedTrial'>;

const button = 'min-h-11 rounded border border-border px-3 text-sm focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent disabled:opacity-40';
const seats = ['OOP', 'IP'] as const;
const addedGainLimits: Partial<Record<number, string>> = { 0.02: 'Quick study', 0.005: 'Standard' };

export function expansionSizeLabel(size: StudyState['appliedExpansions'][number]): string {
  return `${seats[size.actor]} ${size.basisPoints / 100}% ${size.kind}`;
}

function formatGain(value: number): string {
  if (value > 0 && value < 0.00001) return '<0.00001 bb';
  return `${value.toFixed(5)} bb`;
}

export function ExpandedTreeAudit({ state, disabled, onRun, onCancel, onApply }: {
  state: AuditState;
  disabled: boolean;
  onRun: () => void;
  onCancel: () => void;
  onApply: () => void;
}) {
  const { street, audit, previousAudit, auditAdditions, auditUnverified, auditCancelling, recommendation, recommendationOpportunity } = state;
  const pending = state.phase === 'auditing';
  const cards = streetCards[street];
  const startingStreet = streetName(cards);
  const change = audit && previousAudit ? audit.expandedNashConvBb - previousAudit.expandedNashConvBb : null;
  const actionLabel = pending ? 'Cancel audit' : state.replayedTrial ? 'Test more river sizes' : 'Run expanded-tree audit';
  const addedFraction = audit ? (audit.addedResponseGainBb[0] + audit.addedResponseGainBb[1]) / audit.startingPotBb : 0;
  const target = state.options.targetPotFraction;
  const addedGainLimit = addedGainLimits[target];
  const withinLimit = addedGainLimit !== undefined && addedFraction <= target;

  return <section data-river-audit aria-labelledby="study-audit-heading" className="space-y-3 border-t border-border pt-3">
    <div className="flex flex-wrap items-center justify-between gap-2">
      <div className="space-y-1">
        <h2 className="text-sm font-semibold" id="study-audit-heading">Expanded-tree audit</h2>
        {!audit && !pending && <p className="text-muted">Gains from omitted sizes are unmeasured. Audit additional {street} bets and raises against this strategy.</p>}
        {pending && <p className="text-muted">Evaluating a reference strategy with extra {street} sizes. Cancellation takes effect after the current calculation.</p>}
      </div>
      {(!audit || pending || state.replayedTrial && audit.candidates.length > 0) && <button type="button" className={button} disabled={pending ? auditCancelling : disabled} onClick={pending ? onCancel : onRun}>
        {auditCancelling ? 'Cancelling audit…' : actionLabel}
      </button>}
    </div>
    {auditUnverified && !pending && <p className="break-words text-muted">{auditUnverified}</p>}
    {audit && <>
      <dl className="grid grid-cols-2 gap-2 tabular-nums sm:grid-cols-3">
        {seats.map((seat, i) => <div key={seat} className="rounded border border-border p-2">
          <dt className="text-muted">{seat} added response gain</dt>
          <dd className="mt-1 text-sm font-semibold">{formatGain(audit.addedResponseGainBb[i])}</dd>
        </div>)}
        <div className="col-span-2 rounded border border-border p-2 sm:col-span-1">
          <dt className="text-muted">Expanded-tree NashConv</dt>
          <dd className="mt-1 text-sm font-semibold">{formatGain(audit.expandedNashConvBb)}</dd>
          <dd className="text-muted">{(audit.expandedNashConvBb / audit.startingPotBb * 100).toFixed(3)}% of starting pot</dd>
          <dd className="text-muted">Expanded exploitability {formatGain(audit.expandedExploitabilityBb)} · NashConv / 2</dd>
        </div>
      </dl>
      <p className="text-muted"><span className="font-semibold text-fg">Total added NashConv {(addedFraction * 100).toFixed(3)}%</span> of starting pot{addedGainLimit && ` · ${addedFraction <= target ? 'within' : 'above'} the ${addedGainLimit} added-gain limit of ${target * 100}%`}.</p>
      {change !== null && <p className="text-fg">On the same expanded tree and reference strategy, NashConv {change === 0 ? 'matched the previous audit' : `${change < 0 ? 'decreased' : 'increased'} by ${formatGain(Math.abs(change))}`}.{change > 0 && ' The previous menu had lower total exploitability in this test.'}</p>}
      <p className="text-muted">Exact responses for the tested tree. Expanded-tree NashConv includes the configured game’s response gains. After the first added action, the defending player follows the expanded reference strategy.</p>
      {state.replayedTrial && <p>The new solve reproduced the tested river strategy. The comparison uses its verified audit.</p>}
      {audit.candidates.length > 0 && <details>
        <summary className="min-h-11 cursor-pointer">Sizes tested on the {startingStreet.toLowerCase()}</summary>
        <ul className="space-y-1 text-muted">
          {seats.map((seat, actor) => {
            const sizes = auditAdditions.filter(size => size.actor === actor);
            if (sizes.length === 0) return null;
            const bets = sizes.filter(size => size.kind === 'bet').map(size => `${size.basisPoints / 100}%`);
            const raises = sizes.filter(size => size.kind === 'raise').map(size => `${size.basisPoints / 100}%`);
            return <li key={seat}>{seat} {[
              bets.length > 0 && `bets ${bets.join(', ')} of pot`,
              raises.length > 0 && `raises ${raises.join(', ')} of pot after calling`,
            ].filter(Boolean).join(' · ')}</li>;
          })}
        </ul>
        <p className="mt-2 text-muted">The audit adds these sizes to the configured {street} grid wherever betting rules allow them. Later streets use their configured sizes.</p>
        <h3 className="mt-3 font-semibold">Gain by first added action</h3>
        <p className="text-muted">Each row allows one new action at the indicated decision, then all expanded continuations. These gains overlap and cannot be summed.</p>
        <ul className="mt-2 divide-y divide-border tabular-nums">
          {audit.candidates.map(candidate => <li key={[...candidate.path, candidate.actionId].join('/')} className="flex flex-wrap justify-between gap-x-2 py-1">
            <span>{seats[candidate.actor]} · {[...candidate.path, candidate.actionId].map((_, i, path) => pathEventLabel(path, i, cards)).join(' → ')}</span>
            <span>{formatGain(candidate.gainBb)}</span>
          </li>)}
        </ul>
      </details>}
      {state.riverTrials.length > 0 && <div>
        <h3 className="font-semibold">Expanded NashConv after re-solving each river size</h3>
        <ul className="mt-1 divide-y divide-border tabular-nums">
          {state.riverTrials.map(({ size, audit: trial }) => <li key={expansionSizeLabel(size)} className="flex justify-between gap-2 py-1">
            <span>{expansionSizeLabel(size)}</span>
            <span>{(trial.expandedNashConvBb / trial.startingPotBb * 100).toFixed(3)}% of pot</span>
          </li>)}
        </ul>
      </div>}
      {state.recommendationReason === 'no-improvement' && <p>Keep this menu. None of the tested additions lowered expanded NashConv.</p>}
      {state.recommendationReason === 'trials-unavailable' && <p>No river addition could be verified within the trial limits. Keep this menu or test a size in Custom.</p>}
      {state.recommendationReason === 'grid-full' && <p>Each grid with a profitable addition already has three sizes. Edit that grid to make room.</p>}
      {state.recommendationReason === 'no-material-gain' && <p>No individual opening bet or response tested here added a measurable gain.</p>}
      {recommendation && <div className="space-y-2">
        <p><span className="font-semibold">{withinLimit ? 'Optional' : 'Suggested'} {street} size</span> · {expansionSizeLabel(recommendation)}{recommendation.kind === 'raise' && ' (pot after calling)'}</p>
        {recommendationOpportunity && <p className="text-muted">Response gain with this as the first added action is {formatGain(recommendationOpportunity.gainBb)} {recommendationOpportunity.path.length > 0
          ? <>after {recommendationOpportunity.path.map((_, i) => pathEventLabel(recommendationOpportunity.path, i, cards).toLowerCase()).join(' → ')}</>
          : 'at the starting decision'}.</p>}
        <p className="text-muted">{street === 'river'
          ? 'This size gave the lowest expanded NashConv among the tested additions. Applying it starts a new solve at your selected quality.'
          : 'The new solve adds this size at your selected quality. Expanded NashConv can rise or fall. Run another audit to measure it.'}</p>
        <button type="button" className={withinLimit ? button : `${button} bg-accent text-accent-fg`} disabled={disabled} onClick={onApply}>Try this size and solve</button>
      </div>}
    </>}
  </section>;
}
