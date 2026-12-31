import type { LiveFeedback } from './live-types';
import { requireData, validateActions } from './protocol';
import type { RiverView } from './types';

/** Compare one action using the frozen continuation for the hero's exact combo. */
export function gradeLiveAction(view: RiverView, hero: 0 | 1, heroKey: number, actionId: string): LiveFeedback {
  requireData((hero === 0 || hero === 1) && view.state.phase === 'decision' && view.state.toAct === hero, 'live feedback actor');
  validateActions(view.actions);
  const choice = view.actions.findIndex(action => action.id === actionId);
  requireData(choice >= 0, 'live feedback action');

  const matches = view.rows.filter(row => row.comboKey === heroKey);
  requireData(matches.length === 1, 'live feedback combo');
  const { probabilities, actionEvBb, policyEvBb } = matches[0];
  requireData(probabilities.length === view.actions.length &&
    probabilities.every(p => Number.isFinite(p) && p >= 0 && p <= 1 + 1e-9) &&
    Math.abs(probabilities.reduce((total, p) => total + p, 0) - 1) <= 1e-8, 'live feedback probabilities');
  requireData(actionEvBb.length === view.actions.length &&
    actionEvBb.every(ev => ev === null || Number.isFinite(ev)) &&
    (policyEvBb === null || Number.isFinite(policyEvBb)), 'live feedback EVs');

  // The best action is only known when every modeled action has a conditional value.
  const bestEvBb = actionEvBb.every(ev => ev !== null) ? Math.max(...actionEvBb) : null;
  const chosenEvBb = actionEvBb[choice];
  return {
    path: [...view.path],
    board: [...view.state.board],
    choice: actionId,
    actions: view.actions.map((action, i) => ({ action: { ...action }, probability: probabilities[i], evBb: actionEvBb[i] })),
    policyEvBb,
    bestEvBb,
    lossBb: bestEvBb === null || chosenEvBb === null ? null : bestEvBb - chosenEvBb,
  };
}
