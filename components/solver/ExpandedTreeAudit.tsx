import type { ExpansionSize } from '@/lib/postflop/expansion';
import type { StudyState } from '@/lib/postflop/session';
import { pathEventLabel, streetCards, streetName } from '@/lib/postflop/study';

type AuditState = Pick<StudyState, 'street' | 'phase' | 'options' | 'audit' | 'previousAudit' | 'auditAdditions' | 'adaptiveAudit' | 'auditUnverified' | 'auditCancelling' | 'recommendation' | 'recommendationOpportunity' | 'recommendationReason' | 'riverTrials' | 'replayedTrial' | 'referenceOffer' | 'reusedOffer'>;

const button = 'min-h-11 rounded border border-border px-3 text-sm focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent disabled:opacity-40';
const seats = ['OOP', 'IP'] as const;
const addedGainLimits: Partial<Record<number, string>> = { 0.02: 'Quick study', 0.005: 'Standard' };

export function expansionSizeLabel(size: ExpansionSize): string {
  return `${seats[size.actor]} ${size.basisPoints / 100}% ${size.kind}`;
}

function formatGain(value: number): string {
  if (value > 0 && value < 0.00001) return '<0.00001 bb';
  return `${value.toFixed(5)} bb`;
}

function ExpansionSizes({ additions }: { additions: ExpansionSize[] }) {
  return <ul className="space-y-1 text-muted">
    {seats.map((seat, actor) => {
      const sizes = additions.filter(size => size.actor === actor);
      if (sizes.length === 0) return null;
      const bets = sizes.filter(size => size.kind === 'bet').map(size => `${size.basisPoints / 100}%`);
      const raises = sizes.filter(size => size.kind === 'raise').map(size => `${size.basisPoints / 100}%`);
      return <li key={seat}>{seat} {[
        bets.length > 0 && `bets ${bets.join(', ')} of pot`,
        raises.length > 0 && `raises ${raises.join(', ')} of pot after calling`,
      ].filter(Boolean).join(' · ')}</li>;
    })}
  </ul>;
}

export function ExpandedTreeAudit({ state, compact, disabled, onRun, onRunAdaptive, onCancel, onApply, onChooseReference }: {
  state: AuditState;
  compact?: boolean;
  disabled: boolean;
  onRun: () => void;
  onRunAdaptive?: () => void;
  onCancel: () => void;
  onApply: () => void;
  onChooseReference: () => void;
}) {
  const { street, audit, previousAudit, auditAdditions, adaptiveAudit, auditUnverified, auditCancelling, recommendation, recommendationOpportunity, referenceOffer, reusedOffer } = state;
  const pending = state.phase === 'auditing';
  const cards = streetCards[street];
  const startingStreet = streetName(cards);
  const change = audit && previousAudit ? audit.expandedNashConvBb - previousAudit.expandedNashConvBb : null;
  const repeatRiverAudit = street === 'river' && (state.replayedTrial || reusedOffer) && !!audit?.candidates.length;
  const offerAdaptive = onRunAdaptive && !pending && !adaptiveAudit;
  const actionLabel = pending ? 'Cancel audit' : repeatRiverAudit ? 'Test more river sizes' : 'Run expanded-tree audit';
  const addedFraction = audit ? (audit.addedResponseGainBb[0] + audit.addedResponseGainBb[1]) / audit.startingPotBb : 0;
  const target = state.options.targetPotFraction;
  const addedGainLimit = addedGainLimits[target];
  const withinLimit = addedGainLimit !== undefined && addedFraction <= target;
  const revisedNashConv = referenceOffer?.audit?.expandedNashConvBb ?? referenceOffer?.snapshot.quality.nashConvBb;

  const brief = compact && !audit && !pending && !auditUnverified;
  return <section data-river-audit aria-labelledby="study-audit-heading" className={brief ? '' : 'w-full space-y-3 border-t border-border pt-3'}>
    <div className="flex flex-wrap items-center justify-between gap-2">
      <div className={brief ? 'sr-only' : 'space-y-1'}>
        <h2 className="text-sm font-semibold" id="study-audit-heading">Expanded-tree audit</h2>
        {!audit && !pending && <p className="text-muted">Gains from omitted sizes are unmeasured. Audit additional {street} bets and raises against this strategy.</p>}
        {pending && <p className="text-muted">Evaluating a reference strategy with extra {street} sizes. Cancellation takes effect after the current calculation.</p>}
      </div>
      <div className="flex flex-wrap gap-2">
        {(!audit || pending || repeatRiverAudit || (adaptiveAudit && !reusedOffer)) && <button type="button" className={brief ? 'min-h-10 text-sm font-medium text-accent hover:underline disabled:opacity-40' : button} disabled={pending ? auditCancelling : disabled} onClick={pending ? onCancel : onRun}>
          {auditCancelling ? 'Cancelling audit…' : actionLabel}
        </button>}
        {offerAdaptive && <button type="button" className={brief ? 'min-h-10 pl-2 text-sm font-medium text-accent hover:underline disabled:opacity-40' : button} disabled={disabled} aria-describedby="study-adaptive-audit-scope" onClick={onRunAdaptive}>Run adaptive audit</button>}
      </div>
    </div>
    {offerAdaptive && <p id="study-adaptive-audit-scope" className={brief ? 'sr-only' : 'text-muted'}>Selects omitted flop sizes using the pot, stacks and configured wagers. The 0.5% NashConv target covers only the resulting menu.</p>}
    {auditUnverified && !pending && <p className="break-words text-muted">{auditUnverified}</p>}
    {audit && <>
      {adaptiveAudit && <div className="space-y-1 text-muted">
        <p>Adaptive audit screened {adaptiveAudit.screenedCandidates} candidates across the player menus. Of {adaptiveAudit.legalCandidates} legal choices, the solver added {auditAdditions.length} {auditAdditions.length === 1 ? 'size' : 'sizes'}.</p>
        <ExpansionSizes additions={auditAdditions} />
        <p>{adaptiveAudit.warmStart ? 'Training started from the original strategy.' : 'Training used the regular initialization.'} The reference met 0.5% NashConv for the included sizes.</p>
      </div>}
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
      {reusedOffer && !audit.candidates.length
        ? <p className="text-muted">The active strategy includes every size from this audit’s expanded menu.</p>
        : <p className="text-muted">Exact responses for the tested tree. Expanded-tree NashConv includes the configured game’s response gains. After the first added action, the defending player follows the expanded reference strategy.</p>}
      {state.replayedTrial && <p>The new solve reproduced the tested river strategy. The comparison uses its verified audit.</p>}
      {reusedOffer && <p>The active strategy is the qualified strategy from this audit.</p>}
      {audit.candidates.length > 0 && <details>
        <summary className="min-h-11 cursor-pointer">Sizes tested on the {startingStreet.toLowerCase()}</summary>
        {!adaptiveAudit && <ExpansionSizes additions={auditAdditions} />}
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
      {referenceOffer && revisedNashConv !== undefined && <div className="space-y-2 rounded border border-border p-3">
        <h3 className="text-sm font-semibold">{referenceOffer.audit ? 'Verified river size set' : 'Verified expanded menu'}</h3>
        <p>{referenceOffer.audit ? `Adds ${referenceOffer.additions.length} river sizes.` : `Adds all ${referenceOffer.additions.length} audited ${street} sizes.`} The strategy is already solved at your selected quality.</p>
        {referenceOffer.audit && <ExpansionSizes additions={referenceOffer.additions} />}
        <p className="text-muted tabular-nums" id="study-reference-comparison">Expanded NashConv on the same tree {(audit.expandedNashConvBb / audit.startingPotBb * 100).toFixed(3)}% → {(revisedNashConv / audit.startingPotBb * 100).toFixed(3)}% of starting pot.</p>
        <button type="button" className={`${button} bg-accent text-accent-fg`} disabled={disabled} aria-describedby="study-reference-comparison" onClick={onChooseReference}>Use verified menu</button>
      </div>}
      {state.riverTrials.length > 0 && <details>
        <summary className="min-h-11 cursor-pointer">Expanded NashConv after re-solving each river size</summary>
        <ul className="divide-y divide-border tabular-nums">
          {state.riverTrials.map(({ size, audit: trial }) => <li key={expansionSizeLabel(size)} className="flex justify-between gap-2 py-1">
            <span>{expansionSizeLabel(size)}</span>
            <span>{(trial.expandedNashConvBb / trial.startingPotBb * 100).toFixed(3)}% of pot</span>
          </li>)}
        </ul>
      </details>}
      {!referenceOffer && state.recommendationReason === 'no-improvement' && <p>Keep this menu. None of the tested additions lowered expanded NashConv.</p>}
      {!referenceOffer && state.recommendationReason === 'trials-unavailable' && <p>No river addition could be verified within the trial limits. Keep this menu or test a size in Custom.</p>}
      {!referenceOffer && state.recommendationReason === 'grid-full' && <p>Each grid with a profitable addition already has three sizes. Edit that grid to make room.</p>}
      {!referenceOffer && state.recommendationReason === 'no-material-gain' && <p>No individual opening bet or response tested here added a measurable gain.</p>}
      {recommendation && <div className="space-y-2">
        <p><span className="font-semibold">{referenceOffer || withinLimit ? 'Optional' : 'Suggested'} {street} size</span> · {expansionSizeLabel(recommendation)}{recommendation.kind === 'raise' && ' (pot after calling)'}</p>
        {recommendationOpportunity && <p className="text-muted">Response gain with this as the first added action is {formatGain(recommendationOpportunity.gainBb)} {recommendationOpportunity.path.length > 0
          ? <>after {recommendationOpportunity.path.map((_, i) => pathEventLabel(recommendationOpportunity.path, i, cards).toLowerCase()).join(' → ')}</>
          : 'at the starting decision'}.</p>}
        <p className="text-muted">{street === 'river'
          ? 'This size gave the lowest expanded NashConv among the single-size trials. Applying it starts a new solve at your selected quality.'
          : 'The new solve adds this size at your selected quality. Expanded NashConv can rise or fall. Run another audit to measure it.'}</p>
        <button type="button" className={referenceOffer || withinLimit ? button : `${button} bg-accent text-accent-fg`} disabled={disabled} onClick={onApply}>{referenceOffer ? 'Try just this size and solve' : 'Try this size and solve'}</button>
      </div>}
    </>}
  </section>;
}
