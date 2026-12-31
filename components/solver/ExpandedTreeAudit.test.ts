import { createElement } from 'react';
import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it, vi } from 'vitest';
import { testSnapshot } from '@/lib/postflop/test-support';
import type { ExpandedAudit } from '@/lib/postflop/types';
import { ExpandedTreeAudit } from './ExpandedTreeAudit';

const audit: ExpandedAudit = {
  baseGameKey: 'game', baseStrategyKey: 'strategy', expandedGameKey: 'expanded-game', expandedStrategyKey: 'expanded-strategy',
  startingPotBb: 10,
  profileValueBb: [5, 5], restrictedBestResponseValueBb: [5.01, 5.02], expandedBestResponseValueBb: [5.04, 5.04],
  restrictedNashConvBb: 0.03, expandedNashConvBb: 0.08, expandedExploitabilityBb: 0.04,
  responseGainBb: [0.04, 0.04], addedResponseGainBb: [0.03, 0.02],
  candidates: [{ path: ['check'], actor: 1, actionId: 'wager:5000', wagerTargetChips: 5000, gainBb: 0.015 }],
};

type AuditState = Parameters<typeof ExpandedTreeAudit>[0]['state'];

function render(patch: Partial<AuditState> = {}, adaptiveAvailable = false) {
  const state: AuditState = {
    street: 'turn', phase: 'ready', audit: null, previousAudit: null, auditAdditions: [], riverTrials: [], replayedTrial: false,
    auditUnverified: null, auditCancelling: false, recommendation: null, recommendationOpportunity: null, recommendationReason: null,
    referenceOffer: null, reusedOffer: false, adaptiveAudit: null,
    options: { targetPotFraction: 0.02, memoryBudgetBytes: 536870912 },
    ...patch,
  };
  return renderToStaticMarkup(createElement(ExpandedTreeAudit, {
    state, disabled: state.phase === 'auditing' || state.phase === 'activating',
    onRun: vi.fn(), onCancel: vi.fn(), onApply: vi.fn(), onChooseReference: vi.fn(),
    onRunAdaptive: adaptiveAvailable ? vi.fn() : undefined,
  }));
}

describe('expanded-tree audit presentation', () => {
  it('offers an opt-in audit without claiming an unmeasured result', () => {
    const html = render();
    expect(html).toContain('Run expanded-tree audit');
    expect(html).toContain('Gains from omitted sizes are unmeasured');
    expect(html).not.toContain('Expanded-tree NashConv');
    expect(html).not.toContain('Try this size and solve');
    expect(html).not.toContain('Use verified menu');
    expect(html).not.toContain('Run adaptive audit');
  });

  it('offers adaptive sizing alongside the regular audit and reports only the tested sizes', () => {
    const html = render({ street: 'flop' }, true);
    expect(html).toContain('Run expanded-tree audit');
    expect(html).toContain('Run adaptive audit');
    expect(html).toContain('The 0.5% NashConv target covers only the resulting menu.');
    expect(render({ street: 'flop', phase: 'auditing' }, true)).not.toContain('Run adaptive audit');

    const completed = render({
      street: 'flop', audit, auditAdditions: [{ actor: 1, kind: 'bet', basisPoints: 15000 }],
      adaptiveAudit: { screenedCandidates: 58, legalCandidates: 20, warmStart: true },
    }, true);
    expect(completed).toContain('screened 58 candidates across the player menus. Of 20 legal choices, the solver added 1 size');
    expect(completed).toContain('Training started from the original strategy.');
    expect(completed).toContain('The reference met 0.5% NashConv for the included sizes.');
    expect(completed).toContain('Run expanded-tree audit');
  });

  it('offers its own cancel control and retains an explicit unmeasured state on refusal', () => {
    const running = render({ phase: 'auditing' });
    expect(running).toMatch(/<button [^>]*>Cancel audit<\/button>/);
    expect(running).not.toContain('Run expanded-tree audit');
    expect(render({ phase: 'auditing', auditCancelling: true })).toMatch(/<button [^>]*disabled=""[^>]*>Cancelling audit…<\/button>/);
    const refused = render({ auditUnverified: 'The expanded tree exceeds the working-memory budget.' });
    expect(refused).toContain('exceeds the working-memory budget');
    expect(refused).toContain('unmeasured');
    expect(refused).not.toContain('Expanded-tree NashConv');
  });

  it('labels the additional exact gains separately from expanded NashConv and offers the measured size', () => {
    const recommendation = { actor: 1, kind: 'bet', basisPoints: 5000 } as const;
    const html = render({
      audit,
      previousAudit: { ...audit, expandedNashConvBb: 0.1 },
      auditAdditions: [{ actor: 0, kind: 'raise', basisPoints: 10000 }, recommendation],
      recommendation,
      recommendationOpportunity: { ...recommendation, path: ['check'], actionId: 'wager:5000', target: 5000, gainBb: 0.015 },
    });
    expect(html).toMatch(/OOP added response gain<\/dt><dd[^>]*>0\.03000 bb/);
    expect(html).toMatch(/IP added response gain<\/dt><dd[^>]*>0\.02000 bb/);
    expect(html).toMatch(/Expanded-tree NashConv<\/dt><dd[^>]*>0\.08000 bb/);
    for (const content of [
      'decreased by 0.02000 bb', 'defending player follows the expanded reference strategy', 'Sizes tested on the turn',
      'raises 100% of pot after calling', 'IP 50% bet', '0.01500 bb after check', 'Try this size and solve',
      'Expanded exploitability 0.04000 bb', 'Total added NashConv 0.500%', 'within the Quick study added-gain limit of 2%',
    ]) expect(html).toContain(content);
    expect(render({ audit })).not.toContain('Try this size and solve');
    expect(html).toContain('Check → Wager to 5bb');
    expect(render({ audit, recommendationReason: 'grid-full' })).toContain('already has three sizes');
    expect(render({ audit, recommendationReason: 'no-material-gain' })).toContain('No individual opening bet');
  });

  it('uses the Standard added-gain screen and leaves other target presets unscreened', () => {
    const result: ExpandedAudit = { ...audit, addedResponseGainBb: [0.05, 0.02] };
    const options = { targetPotFraction: 0.005, memoryBudgetBytes: 536870912 };
    expect(render({ audit: result, options })).toContain('above the Standard added-gain limit of 0.5%');
    const balanced = render({ audit: result, options: { ...options, targetPotFraction: 0.01 } });
    expect(balanced).toContain('Total added NashConv 0.700%');
    expect(balanced).not.toContain('added-gain limit');
  });

  it('labels failed trials, worse revisions and exact river replays', () => {
    const decline = render({ audit, street: 'river', recommendationReason: 'no-improvement' });
    expect(decline).toContain('None of the tested additions lowered expanded NashConv');
    expect(decline).not.toContain('Try this size and solve');
    const replay = render({ audit, previousAudit: { ...audit, expandedNashConvBb: 0.06 }, street: 'river', replayedTrial: true });
    expect(replay).toContain('previous menu had lower total exploitability');
    expect(replay).toContain('Test more river sizes');
    expect(replay).toContain('reproduced the tested river strategy');
  });

  it('offers the full qualified reference and preserves an exploratory single-size option', () => {
    const recommendation = { actor: 1, kind: 'bet', basisPoints: 5000 } as const;
    const additions = [{ actor: 0, kind: 'raise', basisPoints: 10000 } as const, recommendation];
    const referenceOffer = { snapshot: testSnapshot(), additions };
    const html = render({ audit, auditAdditions: additions, recommendation, referenceOffer });
    expect(html).toContain('Adds all 2 audited turn sizes');
    expect(html).toContain('0.800% → 0.100% of starting pot');
    expect(html).toContain('Use verified menu');
    expect(html).toContain('Try just this size and solve');
    expect(render({ audit, referenceOffer, phase: 'activating' })).toMatch(/<button [^>]*disabled=""[^>]*>Use verified menu<\/button>/);
  });

  it('shows a joint river offer with its added sizes and the exact common-tree result', () => {
    const referenceOffer = {
      snapshot: testSnapshot(),
      additions: [{ actor: 0, kind: 'bet', basisPoints: 5000 } as const, { actor: 1, kind: 'raise', basisPoints: 5000 } as const],
      audit: { ...audit, expandedNashConvBb: 0.03 },
    };
    const html = render({ audit, street: 'river', referenceOffer, recommendationReason: 'no-improvement' });
    expect(html).toContain('Adds 2 river sizes');
    expect(html).toContain('OOP bets 50% of pot');
    expect(html).toContain('IP raises 50% of pot after calling');
    expect(html).toContain('0.800% → 0.300% of starting pot');
    expect(html).not.toContain('Keep this menu');
  });

  it('identifies the active verified reference after adoption', () => {
    const html = render({ audit: { ...audit, candidates: [] }, reusedOffer: true });
    expect(html).toContain('active strategy includes every size');
    expect(html).toContain('qualified strategy from this audit');
    expect(html).not.toContain('Use verified menu');
  });
});
