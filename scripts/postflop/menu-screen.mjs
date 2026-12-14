// Offline only. A browser solve cannot establish the cost of missing sizes.
import { readFileSync } from 'node:fs';
import { pathToFileURL } from 'node:url';

export function screenOmittedSizes(report) {
  if (report.schema !== 'postflop-betting-menu-audit-v1') throw new Error('Expected a frozen betting menu audit');
  const limitPercentPot = new Map([[0.005, 0.5], [0.02, 2]]).get(report.targetPotFraction);
  if (!limitPercentPot) throw new Error('No omitted-size threshold defined for this tolerance');
  return report.cases.flatMap(spot => ['wide', 'root', 'raise'].map(menu => {
    const attack = spot.expandedAttacks?.[menu];
    const candidate = spot.withinMenus?.[menu];
    const row = { id: spot.id, split: spot.split, menu, limitPercentPot };
    const eligible = attack?.status === 'measured' && attack.candidateQualified && attack.controlQualified
      && [candidate, spot.commonControl].every(run => run?.status === 'qualified'
        && run.snapshot.quality.requestedPotFraction === report.targetPotFraction);
    const classify = extension => {
      const added = extension?.addedNashConvPercentPot;
      if (!eligible || !Number.isFinite(added) || added < 0) return 'unverified';
      if (candidate.snapshot.gameKey === spot.withinMenus.original?.snapshot?.gameKey) return 'unchanged';
      return added <= limitPercentPot ? 'within-limit' : 'over-limit';
    };
    return { ...row, largerControlRows: classify(attack?.largerControlRows), checkCall: classify(attack?.checkCall) };
  }));
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  console.log(JSON.stringify(screenOmittedSizes(JSON.parse(readFileSync(0, 'utf8'))), null, 2));
}
