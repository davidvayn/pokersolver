import { applyExpansionBatch, buildAdaptiveGame, buildExpandedGame, expansionShortlist, jointRiverShortlist, MAX_EXPANSION_ACTIONS, referenceExpansionFits } from './expansion';
import type { ExpansionSize } from './expansion';
import type { AdaptiveAudit, CoreAction, ExpandedAudit, PostflopGameSpec, RetainedPolicy, RiverCheckpoint, RiverOptions, RiverRuntime, RiverSnapshot, RiverTrial, RiverView } from './types';

const finite = (v: unknown): v is number => typeof v === 'number' && Number.isFinite(v);
const integer = (v: unknown): v is number => finite(v) && Number.isSafeInteger(v) && v >= 0;
const probability = (v: unknown): v is number => finite(v) && v >= 0 && v <= 1 + 1e-9;
const close = (a: number, b: number) => Math.abs(a-b) <= 1e-8 * Math.max(1, Math.abs(a), Math.abs(b));
const pair = (v: unknown, valid: (v: unknown) => boolean) => Array.isArray(v) && v.length === 2 && v.every(valid);
const object = (v: unknown) => v !== null && typeof v === 'object' && !Array.isArray(v);
export const isKey = (v: unknown): v is string => typeof v === 'string' && /^[a-f0-9]{64}$/.test(v);
export const samePath = (a: string[], b: string[]) => a.length === b.length && a.every((v,i) => v === b[i]);
export function requireData(ok: unknown, detail: string): asserts ok {
  if (!ok) throw new Error(`Invalid postflop data: ${detail}`);
}
export function validPath(path: unknown): path is string[] {
  return Array.isArray(path) && path.length <= 128 && path.every(v => typeof v === 'string' && /^(?:check|fold|call|wager:[1-9]\d*|card:(?:[0-9]|[1-4][0-9]|5[01]))$/.test(v));
}
export function validateRuntime(value: unknown): asserts value is RiverRuntime {
  requireData(object(value), 'missing runtime');
  const r = value as RiverRuntime;
  requireData(finite(r.elapsedMs) && r.elapsedMs >= 0 && integer(r.allocatorPeakBytes) && integer(r.wasmMemoryBytes), 'runtime counters');
  if (r.computeThreads !== undefined) requireData([1,4,8,10].includes(r.computeThreads), 'compute lanes');
  if (r.phases !== undefined) requireData(object(r.phases) && ['assetInitializationMs','preparationMs','trainingMs','qualificationMs','firstViewMs'].every(k => {
    const v = r.phases![k as keyof typeof r.phases]; return finite(v) && v >= 0;
  }), 'phase timings');
  if (r.auditPhases !== undefined) requireData(object(r.auditPhases) && ['preparationMs','trainingMs','qualificationMs','comparisonMs'].every(k => {
    const v = r.auditPhases![k as keyof typeof r.auditPhases]; return finite(v) && v >= 0;
  }), 'audit phase timings');
}
const WARM_ALGORITHM = 'exact-flop-turn-river-dcfr-warm-f32x4-f64-v1';

export function validateAdaptiveAudit(
  value: unknown, game: PostflopGameSpec, base: RiverSnapshot, expanded: RiverSnapshot, adaptive: boolean,
): asserts value is AdaptiveAudit | undefined {
  if (!adaptive) {
    requireData(value === undefined && expanded.warmStart === undefined, 'unexpected adaptive audit');
    return;
  }
  requireData(game.board.length === 3 && base.quality.requestedPotFraction === 0.005 && object(value), 'adaptive audit eligibility');
  const selection = buildAdaptiveGame(game);
  const result = value as AdaptiveAudit;
  requireData(selection.actions.length > 0 && result.screenedCandidates === selection.screenedCandidates &&
    result.legalCandidates === selection.legalCandidates && result.warmStart === (expanded.warmStart !== undefined) &&
    (!result.warmStart || expanded.warmStart?.[0] === base.strategyKey), 'adaptive audit source or screening');
}

export function validateSnapshot(value: unknown, game: PostflopGameSpec, options: RiverOptions, qualified = false): asserts value is RiverSnapshot {
  requireData(object(value), 'missing snapshot'); const s = value as RiverSnapshot;
  requireData(s.schemaVersion === 1 && isKey(s.gameKey) && isKey(s.strategyKey) && s.evBasis === 'incremental-from-study-root', 'snapshot identity/basis');
  requireData(typeof s.algorithm === 'string' && s.algorithm.length > 0 && typeof s.layout === 'string', 'algorithm/layout');
  if (s.algorithm === WARM_ALGORITHM || s.warmStart !== undefined) {
    requireData(s.algorithm === WARM_ALGORITHM && game.board.length === 3 && Array.isArray(s.warmStart) &&
      s.warmStart.length === 2 && isKey(s.warmStart[0]) && finite(s.warmStart[1]) && s.warmStart[1] > 0, 'warm start identity');
  }
  requireData([s.iterations,s.nodes,s.geometryNodes,s.boardContexts,s.boardKernels,s.comboActionCells,s.estimatedPeakBytes].every(integer) && s.iterations > 0 && s.nodes > 0, 'snapshot counters');
  requireData(s.estimatedPeakBytes <= options.memoryBudgetBytes && s.iterations <= 10_000_000, 'declared resource limits');
  validateQuality(s.quality, game, options, qualified);
}

export function validateCheckpoint(value: unknown, game: PostflopGameSpec, options: RiverOptions): asserts value is RiverCheckpoint {
  requireData(object(value), 'missing checkpoint');
  const c = value as RiverCheckpoint;
  requireData(isKey(c.gameKey) && integer(c.iterations) && c.iterations > 0 && c.iterations <= 10_000_000, 'checkpoint identity');
  validateQuality(c.quality, game, options, false);
  requireData(!c.quality.qualified && !('strategyKey' in c), 'unexpected intermediate strategy');
}

export function validateExpandedAudit(value: unknown, game: PostflopGameSpec, base: RiverSnapshot, expanded: RiverSnapshot, allowSameGame = false, adaptive = false): asserts value is ExpandedAudit {
  requireData(object(value), 'missing expanded audit');
  const audit = value as ExpandedAudit;
  const sameGame = base.gameKey === expanded.gameKey;
  requireData(audit.baseGameKey === base.gameKey && audit.baseStrategyKey === base.strategyKey &&
    audit.expandedGameKey === expanded.gameKey && audit.expandedStrategyKey === expanded.strategyKey &&
    (sameGame ? allowSameGame && base.strategyKey === expanded.strategyKey : base.strategyKey !== expanded.strategyKey), 'expanded audit identity');
  const { quality } = base;
  requireData(audit.startingPotBb === quality.startingPotBb && audit.restrictedNashConvBb === quality.nashConvBb &&
    pair(audit.profileValueBb, finite) && audit.profileValueBb.every((v, p) => v === quality.profileValueBb[p]) &&
    pair(audit.restrictedBestResponseValueBb, finite) &&
    audit.restrictedBestResponseValueBb.every((v, p) => v === quality.bestResponseValueBb[p]), 'expanded audit baseline');
  const gain = (v: unknown): v is number => finite(v) && v >= 0;
  requireData(pair(audit.expandedBestResponseValueBb, finite) && pair(audit.responseGainBb, gain) &&
    pair(audit.addedResponseGainBb, gain) && gain(audit.expandedNashConvBb) && gain(audit.expandedExploitabilityBb), 'expanded response values');
  requireData(audit.responseGainBb.every((v, p) => close(v, audit.expandedBestResponseValueBb[p] - audit.profileValueBb[p])) &&
    audit.addedResponseGainBb.every((v, p) => close(v, audit.expandedBestResponseValueBb[p] - audit.restrictedBestResponseValueBb[p])) &&
    close(audit.expandedNashConvBb, audit.responseGainBb[0] + audit.responseGainBb[1]) &&
    close(audit.expandedExploitabilityBb, audit.expandedNashConvBb / 2), 'expanded response totals');
  const expected = (adaptive ? buildAdaptiveGame(game) : buildExpandedGame(game)).actions;
  requireData(Array.isArray(audit.candidates) && (sameGame ? audit.candidates.length === 0 : audit.candidates.length > 0) &&
    audit.candidates.length <= MAX_EXPANSION_ACTIONS && audit.candidates.length === expected.length, 'expanded candidate count');
  if (sameGame) {
    requireData(base.iterations === expanded.iterations && base.algorithm === expanded.algorithm &&
      audit.restrictedNashConvBb === expanded.quality.nashConvBb &&
      audit.profileValueBb.every((v, p) => v === expanded.quality.profileValueBb[p]) &&
      audit.expandedBestResponseValueBb.every((v, p) => v === quality.bestResponseValueBb[p] && v === expanded.quality.bestResponseValueBb[p]) &&
      audit.addedResponseGainBb.every(v => v === 0) && close(audit.expandedNashConvBb, quality.nashConvBb),
      'response gains on the unchanged reference');
  }
  const tolerance = 1e-9 * (1 + audit.startingPotBb + (game.stacks[0] + game.stacks[1]) / game.unitsPerBb);
  const seen = new Set<number>();
  for (const candidate of audit.candidates) {
    requireData(object(candidate) && validPath(candidate.path) && candidate.path.length <= 2 &&
      (candidate.actor === 0 || candidate.actor === 1) && integer(candidate.wagerTargetChips) && candidate.wagerTargetChips > 0 &&
      candidate.actionId === `wager:${candidate.wagerTargetChips}` && gain(candidate.gainBb) &&
      candidate.gainBb <= audit.addedResponseGainBb[candidate.actor] + tolerance, 'expanded candidate values');
    const index = expected.findIndex(action => action.actor === candidate.actor && action.actionId === candidate.actionId &&
      action.target === candidate.wagerTargetChips && samePath(action.path, candidate.path));
    requireData(index >= 0 && !seen.has(index), 'expanded candidate identity');
    seen.add(index);
  }
}

export function validateRiverTrials(value: unknown, game: PostflopGameSpec, options: RiverOptions, base: RiverSnapshot, expanded: RiverSnapshot, audit: ExpandedAudit): asserts value is RiverTrial[] | undefined {
  if (game.board.length !== 5) {
    requireData(value === undefined, 'river trials outside a river study');
    return;
  }
  const shortlist = expansionShortlist(game, audit.candidates);
  requireData(Array.isArray(value) && value.length <= shortlist.length, 'river trials');
  const gameKeys = new Set([base.gameKey]);
  const strategyKeys = new Set([base.strategyKey]);
  let lastIndex = -1;
  for (const entry of value) {
    requireData(object(entry) && object((entry as RiverTrial).size), 'river trial size');
    const trial = entry as RiverTrial;
    const { actor, kind, basisPoints } = trial.size;
    const index = shortlist.findIndex(size => size.actor === actor && size.kind === kind && size.basisPoints === basisPoints);
    requireData(index > lastIndex, 'river trial shortlist order');
    lastIndex = index;
    const revised = buildExpandedGame(game, [trial.size]);
    requireData(revised.additions.length === 1, 'river trial game');
    validateSnapshot(trial.snapshot, revised.game, options, true);
    requireData(!gameKeys.has(trial.snapshot.gameKey) && !strategyKeys.has(trial.snapshot.strategyKey), 'river trial snapshot identity');
    gameKeys.add(trial.snapshot.gameKey);
    strategyKeys.add(trial.snapshot.strategyKey);
    const sameReference = trial.snapshot.gameKey === expanded.gameKey && buildExpandedGame(game).additions.length === 1;
    validateExpandedAudit(trial.audit, revised.game, trial.snapshot, expanded, sameReference);
  }
}

export function validatePinnedSnapshot(snapshot: RiverSnapshot, expected: RiverSnapshot) {
  const { quality } = snapshot;
  requireData(snapshot.gameKey === expected.gameKey && snapshot.strategyKey === expected.strategyKey &&
    snapshot.iterations === expected.iterations && snapshot.algorithm === expected.algorithm &&
    snapshot.warmStart?.[0] === expected.warmStart?.[0] && snapshot.warmStart?.[1] === expected.warmStart?.[1] &&
    quality.nashConvBb === expected.quality.nashConvBb &&
    quality.profileValueBb.every((v, p) => v === expected.quality.profileValueBb[p]) &&
    quality.bestResponseValueBb.every((v, p) => v === expected.quality.bestResponseValueBb[p]), 'retained snapshot identity');
}

function sameSizes(sizes: ExpansionSize[], expected: ExpansionSize[]) {
  return sizes.length === expected.length && sizes.every((size, i) => {
    const other = expected[i];
    return size.actor === other.actor && size.kind === other.kind && size.basisPoints === other.basisPoints;
  });
}

export function validateRetainedPolicy(value: unknown, game: PostflopGameSpec, options: RiverOptions, base: RiverSnapshot, expanded: RiverSnapshot, audit: ExpandedAudit, adaptive = false): asserts value is RetainedPolicy | undefined {
  if (value === undefined) return;
  requireData(object(value), 'missing retained policy');
  const retained = value as RetainedPolicy;
  requireData(Array.isArray(retained.additions) && retained.additions.length > 0 &&
    retained.additions.length <= MAX_EXPANSION_ACTIONS &&
    retained.additions.every(size => object(size)), 'retained policy sizes');
  if (retained.audit === undefined) {
    const reference = adaptive ? buildAdaptiveGame(game) : buildExpandedGame(game);
    requireData(game.board.length < 5 && sameSizes(retained.additions, reference.additions) &&
      referenceExpansionFits(game, retained.additions, adaptive), 'retained reference sizes');
    validateSnapshot(retained.snapshot, reference.game, options, true);
    validatePinnedSnapshot(retained.snapshot, expanded);
    requireData(retained.snapshot.quality.nashConvBb < audit.expandedNashConvBb, 'retained reference improvement');
  } else {
    requireData(game.board.length === 5 &&
      jointRiverShortlist(game, audit.candidates).some(sizes => sameSizes(retained.additions, sizes)), 'retained river sizes');
    const revised = applyExpansionBatch(game, retained.additions);
    validateSnapshot(retained.snapshot, revised, options, true);
    requireData(retained.snapshot.gameKey !== base.gameKey && retained.snapshot.strategyKey !== base.strategyKey, 'retained river identity');
    validateExpandedAudit(retained.audit, revised, retained.snapshot, expanded);
    requireData(retained.audit.expandedNashConvBb < audit.expandedNashConvBb &&
      retained.audit.expandedNashConvBb <= Math.min(retained.snapshot.quality.requestedTargetBb, 0.005 * audit.startingPotBb),
      'retained river comparison');
  }
}

function validateQuality(q: RiverSnapshot['quality'], game: PostflopGameSpec, options: RiverOptions, qualified: boolean) {
  requireData(object(q), 'missing quality');
  requireData(pair(q.profileValueBb, finite) && pair(q.bestResponseValueBb, finite) && pair(q.responseGainBb, v => finite(v) && v >= 0), 'response values');
  requireData([q.nashConvBb,q.exploitabilityBb,q.startingPotBb,q.requestedTargetBb,q.requestedPotFraction,q.attainedPotFraction,q.probabilityResidual,q.conservationResidualBb].every(v => finite(v) && v >= 0), 'quality values');
  const pot = (game.potBeforeStreet + game.streetBets[0] + game.streetBets[1]) / game.unitsPerBb;
  requireData(q.startingPotBb === pot && q.requestedPotFraction === options.targetPotFraction && close(q.requestedTargetBb, pot * options.targetPotFraction), 'requested accuracy changed');
  requireData(q.requestedTargetBb > 0 && close(q.nashConvBb, q.responseGainBb[0]+q.responseGainBb[1]) && close(q.exploitabilityBb, q.nashConvBb/2) && close(q.attainedPotFraction, q.nashConvBb/pot), 'quality totals');
  requireData(close(q.profileValueBb[0]+q.profileValueBb[1], pot) && q.responseGainBb.every((g,p) => close(g, q.bestResponseValueBb[p]-q.profileValueBb[p])), 'payoff/response consistency');
  requireData(q.probabilityResidual <= 1e-12 && q.conservationResidualBb <= 1e-9 * (1+pot+(game.stacks[0]+game.stacks[1])/game.unitsPerBb), 'numerical residuals');
  requireData(typeof q.qualified === 'boolean' && q.qualified === (q.nashConvBb <= q.requestedTargetBb) && (!qualified || q.qualified), 'unqualified snapshot');
}

export function validateActions(actions: CoreAction[]) {
  requireData(Array.isArray(actions) && new Set(actions.map(a => a?.id)).size === actions.length, 'actions');
  for (const a of actions) {
    requireData(object(a) && ['check','fold','call','bet','raise'].includes(a.kind) && typeof a.allIn === 'boolean', 'action kind');
    requireData(a.kind === 'bet' || a.kind === 'raise' ? integer(a.target) && a.target > 0 && a.id === `wager:${a.target}` : a.target === null && a.id === a.kind, 'action target');
  }
}
export function validateView(value: unknown, game: PostflopGameSpec, snapshot: RiverSnapshot, requested: string[], restore = false): asserts value is RiverView {
  requireData(object(value), 'missing view'); const v = value as RiverView;
  requireData(v.gameKey === snapshot.gameKey && v.strategyKey === snapshot.strategyKey && integer(v.nodeId), 'view identity');
  requireData(validPath(v.path) && (restore ? v.path.length <= requested.length && v.path.every((id,i) => id === requested[i]) : samePath(v.path, requested)), 'unexpected view path');
  requireData(object(v.state), 'missing public state'); const s = v.state;
  const board = [...game.board.slice(0,3).sort((a,b) => a-b), ...game.board.slice(3), ...v.path.filter(id => id.startsWith('card:')).map(id => Number(id.slice(5)))];
  requireData(Array.isArray(s.board) && s.board.length >= 3 && s.board.length <= 5 && new Set(s.board).size === s.board.length && s.board.every(c => integer(c) && c < 52) && samePath(s.board.map(String), board.map(String)), 'public board');
  requireData(pair(s.stacks, integer) && pair(s.streetBets, integer) && integer(s.potBeforeStreet) && integer(s.lastFullRaise) && integer(s.raises) && pair(s.acted, v => typeof v === 'boolean'), 'public amounts');
  requireData(['decision','chance','fold','showdown'].includes(s.phase) && (s.phase === 'decision' ? s.toAct === 0 || s.toAct === 1 : s.toAct === null), 'public phase/actor');
  requireData(s.phase === 'fold' ? s.winner === 0 || s.winner === 1 : s.winner === null, 'public winner');
  requireData(s.phase !== 'showdown' || s.board.length === 5, 'showdown board');
  requireData(s.phase !== 'chance' || s.board.length < 5, 'chance board');
  const total = (a: {potBeforeStreet:number; stacks:number[]; streetBets:number[]}) => a.potBeforeStreet + a.stacks[0]+a.stacks[1]+a.streetBets[0]+a.streetBets[1];
  requireData(total(s) === total(game), 'chip conservation');
  requireData(probability(v.reachProbability) && typeof v.zeroReach === 'boolean' && v.zeroReach === (v.reachProbability === 0), 'line reach');
  validateActions(v.actions);
  requireData(Array.isArray(v.rows) && Array.isArray(v.chanceCards), 'missing rows/cards');
  if (s.phase === 'decision') {
    requireData(v.actions.length > 0 && v.chanceCards.length === 0 && v.terminalValueBb === null, 'decision contents');
    const p = s.toAct!;
    const expected = game.ranges[p].filter(r => r.weight > 0).map(r => r.comboKey).filter(key => {
      const hi = Math.floor((1+Math.sqrt(1+8*key))/2), lo = key-hi*(hi-1)/2; return !s.board.includes(hi) && !s.board.includes(lo);
    });
    const keys = new Set(v.rows.map(r => r?.comboKey));
    requireData(v.rows.length === expected.length && keys.size === expected.length && expected.every(k => keys.has(k)), 'private support');
    for (const r of v.rows) {
      requireData(object(r) && probability(r.posteriorWeight) && Array.isArray(r.probabilities) && r.probabilities.length === v.actions.length && r.probabilities.every(probability) && close(r.probabilities.reduce((a,b) => a+b,0),1), 'combo probabilities');
      requireData(Array.isArray(r.actionEvBb) && r.actionEvBb.length === v.actions.length && (r.actionEvBb.every(x => x === null) ? r.policyEvBb === null && r.posteriorWeight === 0 : r.actionEvBb.every(finite) && finite(r.policyEvBb) && close(r.policyEvBb, r.actionEvBb.reduce<number>((sum,x,i) => sum+x!*r.probabilities[i],0))), 'combo EVs');
    }
    requireData(close(v.rows.reduce((sum,r) => sum+r.posteriorWeight,0), v.zeroReach ? 0 : 1), 'posterior total');
  } else {
    requireData(v.actions.length === 0 && v.rows.length === 0, 'non-decision rows');
    if (s.phase === 'chance') {
      requireData(v.terminalValueBb === null && v.chanceCards.length > 0 && new Set(v.chanceCards.map(c => c?.card)).size === v.chanceCards.length, 'chance contents');
      for (const c of v.chanceCards) requireData(integer(c.card) && c.card < 52 && !s.board.includes(c.card) && (v.zeroReach ? c.probability === null : probability(c.probability)), 'chance probability');
      if (!v.zeroReach) requireData(close(v.chanceCards.reduce((sum,c) => sum+c.probability!,0),1), 'chance total');
    } else requireData(v.chanceCards.length === 0 && (v.zeroReach ? v.terminalValueBb === null : pair(v.terminalValueBb, finite) && close(v.terminalValueBb![0]+v.terminalValueBb![1], snapshot.quality.startingPotBb)), 'terminal values');
  }
}
