import { configuredTargets, wagerGeometry } from './adaptive-sizing';
import { cardsForCombo } from './live-ranges';
import type { LiveCommand, LiveFeedback, LiveFrame, LiveSeat, LiveWeight } from './live-types';
import { requireData, samePath, validateActions, validPath } from './protocol';
import type { CoreAction, CoreState, PostflopGameSpec } from './types';

const COMBOS = 1326;
const MAX_ACTIONS = 19; // Two passive actions, sixteen configured sizes, and an explicit all-in.
const finite = (value: unknown): value is number => typeof value === 'number' && Number.isFinite(value);
const nonnegativeInteger = (value: unknown): value is number =>
  typeof value === 'number' && Number.isSafeInteger(value) && value >= 0;
const probability = (value: unknown): value is number => finite(value) && value >= 0 && value <= 1 + 1e-9;
const close = (a: number, b: number) => Math.abs(a - b) <= 1e-8 * Math.max(1, Math.abs(a), Math.abs(b));
const seat = (value: unknown): value is LiveSeat => value === 0 || value === 1;
const otherSeat = (value: LiveSeat): LiveSeat => value === 0 ? 1 : 0;
const isCombo = (value: unknown): value is number => nonnegativeInteger(value) && value < COMBOS;
const sumPair = (values: [number, number]) => values[0] + values[1];

function hasFields(value: unknown, fields: string[]) {
  return value !== null && typeof value === 'object' && !Array.isArray(value) &&
    Object.keys(value).length === fields.length && fields.every(field => Object.hasOwn(value, field));
}

function denseArray(value: unknown, max: number): value is unknown[] {
  if (!Array.isArray(value) || value.length > max || Object.keys(value).length !== value.length) return false;
  for (let i = 0; i < value.length; i++) if (!Object.hasOwn(value, i)) return false;
  return true;
}

function pair(value: unknown, valid: (entry: unknown) => boolean) {
  return denseArray(value, 2) && value.length === 2 && value.every(valid);
}

function equals<T>(a: T[], b: T[]) {
  return a.length === b.length && a.every((value, i) => value === b[i]);
}

function containsPrefix(path: string[], prefix: string[]) {
  return prefix.length <= path.length && prefix.every((id, i) => path[i] === id);
}

function comboIsAvailable(key: number, support: Set<number>, blockers: number[]) {
  return isCombo(key) && support.has(key) && cardsForCombo(key).every(card => !blockers.includes(card));
}

function validateWeights(weights: LiveWeight[], support: Set<number>, blockers: number[]) {
  requireData(denseArray(weights, COMBOS), 'live range shape');
  const keys = new Set<number>();
  let total = 0;
  for (const row of weights) {
    requireData(hasFields(row, ['comboKey', 'weight']) &&
      comboIsAvailable(row.comboKey, support, blockers) && !keys.has(row.comboKey) &&
      probability(row.weight) && row.weight > 0, 'live range support or weight');
    keys.add(row.comboKey);
    total += row.weight;
  }
  requireData(weights.length === 0 || close(total, 1), 'live range total');
}

function validateLiveActions(actions: CoreAction[]) {
  requireData(denseArray(actions, MAX_ACTIONS) &&
    actions.every(action => hasFields(action, ['id', 'kind', 'target', 'allIn'])), 'live action fields');
  validateActions(actions);
}

function sameAction(a: CoreAction, b: CoreAction) {
  return a.id === b.id && a.kind === b.kind && a.target === b.target && a.allIn === b.allIn;
}

function decisionActions(game: PostflopGameSpec, state: CoreState, hero: LiveSeat): CoreAction[] {
  const toCall = state.streetBets[otherSeat(hero)] - state.streetBets[hero];
  const actions: CoreAction[] = toCall > 0 ? [
    { id: 'fold', kind: 'fold', target: null, allIn: false },
    { id: 'call', kind: 'call', target: null, allIn: state.stacks[hero] <= toCall },
  ] : [{ id: 'check', kind: 'check', target: null, allIn: false }];
  const geometry = wagerGeometry({ ...game, potBeforeStreet: state.potBeforeStreet }, { ...state, toAct: hero });
  if (geometry) {
    const street = game.betting.streets[state.board.length - 3];
    const targets = configuredTargets(street, geometry, game.betting);
    const ownCap = state.streetBets[hero] + state.stacks[hero];
    for (const target of [...targets].sort((a, b) => a - b)) {
      actions.push({ id: `wager:${target}`, kind: geometry.kind, target, allIn: target === ownCap });
    }
  }
  return actions;
}

function validatePublicState(frame: LiveFrame, game: PostflopGameSpec, firstAutomaticStep: number) {
  const { state, path, hero, actions } = frame;
  requireData(hasFields(state, ['board', 'potBeforeStreet', 'stacks', 'streetBets', 'toAct', 'acted',
    'lastFullRaise', 'raises', 'phase', 'winner']), 'live public state fields');
  requireData(pair(state.stacks, nonnegativeInteger) && pair(state.streetBets, nonnegativeInteger) &&
    pair(state.acted, value => typeof value === 'boolean') && nonnegativeInteger(state.potBeforeStreet) &&
    nonnegativeInteger(state.lastFullRaise) && state.lastFullRaise >= game.betting.minBet &&
    nonnegativeInteger(state.raises) && state.raises <= (game.betting.maxRaises ?? 65_535), 'live public amounts');
  const board = [...game.board.slice(0, 3).sort((a, b) => a - b), ...game.board.slice(3)];
  let actor = game.toAct;
  let checked = game.streetBets.every(bet => bet === 0) && game.acted[otherSeat(actor)];
  let closed = false;
  let folded = false;
  for (const [i, id] of path.entries()) {
    requireData(!folded, 'live path after a fold');
    if (id.startsWith('card:')) {
      requireData(closed && board.length < 5, 'live card outside a closed street');
      board.push(Number(id.slice(5)));
      actor = 0;
      checked = false;
      // A card may be followed immediately by another card when stacks are all-in.
      closed = state.stacks.includes(0) && state.phase === 'showdown' && path[i + 1]?.startsWith('card:') === true;
      continue;
    }
    requireData(!closed && (i < firstAutomaticStep || actor !== hero), 'live path skipped a hero decision or continued after a closed street');
    folded = id === 'fold';
    closed = id === 'call' || (id === 'check' && checked);
    checked = id === 'check';
    actor = otherSeat(actor);
  }
  requireData(denseArray(state.board, 5) && equals(state.board, board) && new Set(board).size === board.length, 'live public board');
  requireData(state.potBeforeStreet + sumPair(state.stacks) + sumPair(state.streetBets) ===
    game.potBeforeStreet + sumPair(game.stacks) + sumPair(game.streetBets) &&
    state.potBeforeStreet >= game.potBeforeStreet &&
    state.stacks.every((stack, p) => stack + state.streetBets[p] <= game.stacks[p] + game.streetBets[p]), 'live chip conservation');
  if (path.length === 0) {
    requireData(state.potBeforeStreet === game.potBeforeStreet && equals(state.stacks, game.stacks) &&
      equals(state.streetBets, game.streetBets) && equals(state.acted, game.acted) &&
      state.lastFullRaise === game.lastFullRaise && state.raises === game.raises, 'live root state');
  }

  const last = path.at(-1);
  if (last?.startsWith('card:')) {
    requireData(state.streetBets.every(bet => bet === 0) && state.acted.every(acted => !acted) &&
      state.raises === 0 && state.lastFullRaise === game.betting.minBet, 'live new street state');
  }
  validateLiveActions(actions);
  if (state.phase === 'decision') {
    const opponent = otherSeat(hero);
    requireData(!closed && !folded && actor === hero && state.toAct === hero && state.winner === null &&
      state.stacks[hero] > 0 && state.streetBets[hero] <= state.streetBets[opponent] &&
      (state.stacks[opponent] > 0 || state.streetBets[hero] < state.streetBets[opponent]), 'live decision actor');
    if (last === 'check') {
      requireData(state.streetBets.every(bet => bet === 0) && state.acted[opponent], 'live check state');
    } else if (last?.startsWith('wager:')) {
      requireData(state.streetBets[opponent] === Number(last.slice(6)) && state.acted[opponent], 'live wager state');
    }
    const expected = decisionActions(game, state, hero);
    requireData(actions.length === expected.length && actions.every((action, i) => sameAction(action, expected[i])), 'live decision actions');
  } else {
    const ranOut = last?.startsWith('card:') && state.stacks.includes(0);
    requireData(state.toAct === null && actions.length === 0 &&
      (state.phase === 'fold' ? folded && state.winner === actor && state.streetBets[actor] > state.streetBets[otherSeat(actor)] :
        state.phase === 'showdown' && state.winner === null && board.length === 5 &&
        (closed || ranOut) && state.streetBets.every(bet => bet === 0)), 'live terminal state');
  }
}

function validateFeedback(feedback: LiveFeedback) {
  requireData(hasFields(feedback, ['path', 'board', 'choice', 'actions', 'policyEvBb', 'bestEvBb', 'lossBb']) &&
    denseArray(feedback.path, 128) && validPath(feedback.path) && denseArray(feedback.board, 5) &&
    denseArray(feedback.actions, MAX_ACTIONS), 'live feedback fields');
  requireData(feedback.actions.every(row => hasFields(row, ['action', 'probability', 'evBb']) &&
    probability(row.probability) && (finite(row.evBb) || row.evBb === null)), 'live feedback action values');
  validateLiveActions(feedback.actions.map(row => row.action));
  const chosen = feedback.actions.find(row => row.action.id === feedback.choice);
  requireData(chosen && close(feedback.actions.reduce((sum, row) => sum + row.probability, 0), 1), 'live feedback choice or probabilities');
  const { policyEvBb, bestEvBb, lossBb, actions } = feedback;
  if (actions.every(row => row.evBb !== null)) {
    const best = Math.max(...actions.map(row => row.evBb!));
    requireData(finite(policyEvBb) && close(policyEvBb, actions.reduce((sum, row) => sum + row.probability * row.evBb!, 0)) &&
      finite(bestEvBb) && close(bestEvBb, best) && finite(lossBb) && lossBb >= 0 &&
      close(lossBb, best - chosen.evBb!), 'live feedback EV or loss');
  } else {
    requireData(actions.every(row => row.evBb === null) &&
      policyEvBb === null && bestEvBb === null && lossBb === null, 'live feedback unavailable EVs');
  }
}

function sameFeedback(a: LiveFeedback, b: LiveFeedback) {
  return samePath(a.path, b.path) && equals(a.board, b.board) && a.choice === b.choice &&
    a.policyEvBb === b.policyEvBb && a.bestEvBb === b.bestEvBb && a.lossBb === b.lossBb &&
    a.actions.length === b.actions.length && a.actions.every((row, i) => {
      const old = b.actions[i];
      return sameAction(row.action, old.action) && row.probability === old.probability && row.evBb === old.evBb;
    });
}

function validateContinuity(frame: LiveFrame, command: LiveCommand, previous: LiveFrame | null) {
  requireData(denseArray(frame.feedback, 128), 'live feedback history');
  if (command.kind === 'deal') {
    requireData(frame.hero === command.hero && (command.heroKey === undefined || frame.heroKey === command.heroKey) &&
      samePath(frame.startPath, command.path) && frame.feedback.length === 0, 'live deal identity');
    return frame.startPath.length;
  }
  requireData(previous && previous.state.phase === 'decision' && samePath(previous.path, command.path) &&
    samePath(previous.startPath, frame.startPath) && previous.hero === frame.hero && previous.heroKey === frame.heroKey &&
    containsPrefix(frame.path, command.path) && frame.path[command.path.length] === command.actionId &&
    frame.feedback.length === previous.feedback.length + 1, 'live action continuity');
  frame.feedback.forEach(validateFeedback);
  const step = frame.feedback[previous.feedback.length];
  requireData(samePath(step.path, previous.path) && equals(step.board, previous.state.board) && step.choice === command.actionId &&
    step.actions.length === previous.actions.length &&
    step.actions.every((row, i) => sameAction(row.action, previous.actions[i])) &&
    previous.feedback.every((entry, i) => sameFeedback(frame.feedback[i], entry)), 'live feedback continuity');
  return command.path.length + 1;
}

function validateSettlement(frame: LiveFrame, game: PostflopGameSpec) {
  const { state, settlement } = frame;
  if (state.phase === 'decision') {
    requireData(settlement === null, 'unexpected live settlement');
    return;
  }
  requireData(settlement && hasFields(settlement, ['winner', 'netChips']) &&
    pair(settlement.netChips, Number.isSafeInteger), 'live settlement fields');

  const winner = settlement.winner;
  requireData(state.phase === 'fold' ? winner === state.winner : winner === null || seat(winner), 'live settlement winner');
  const matched = Math.min(...state.streetBets);
  const pot = state.potBeforeStreet + 2 * matched;
  requireData(settlement.netChips.every((net, p) => {
    const awarded = winner === null ? (p === 0 ? Math.ceil(pot / 2) : Math.floor(pot / 2)) : winner === p ? pot : 0;
    return net === state.stacks[p] + state.streetBets[p] - matched + awarded - game.stacks[p];
  }), 'live settlement chips');
}

export function validateLiveFrame(value: unknown, game: PostflopGameSpec, command: LiveCommand, previous: LiveFrame | null): asserts value is LiveFrame {
  requireData(hasFields(value, ['hero', 'heroKey', 'opponentKey', 'startPath', 'path', 'state',
    'actions', 'ranges', 'opponentRange', 'feedback', 'settlement']), 'live frame fields');
  const frame = value as LiveFrame;
  requireData(seat(frame.hero) && denseArray(frame.startPath, 128) && validPath(frame.startPath) &&
    denseArray(frame.path, 128) && validPath(frame.path) && containsPrefix(frame.path, frame.startPath), 'live seat or path');
  const firstAutomaticStep = validateContinuity(frame, command, previous);
  validatePublicState(frame, game, firstAutomaticStep);

  const { hero, state, ranges, heroKey, opponentKey, opponentRange } = frame;
  if (command.kind === 'act' && previous) {
    requireData(state.potBeforeStreet >= previous.state.potBeforeStreet &&
      state.stacks.every((stack, p) => stack + state.streetBets[p] <= previous.state.stacks[p] + previous.state.streetBets[p]), 'live chip continuity');
  }
  const support = game.ranges.map(range => new Set(range.filter(row => row.weight > 0).map(row => row.comboKey)));
  requireData(comboIsAvailable(heroKey, support[hero], state.board), 'live hero combo');
  const opponentBlockers = [...state.board, ...cardsForCombo(heroKey)];
  requireData(state.phase === 'showdown' ? opponentKey !== null &&
    comboIsAvailable(opponentKey, support[otherSeat(hero)], opponentBlockers) : opponentKey === null, 'live opponent card visibility or blockers');
  requireData(denseArray(ranges, 2) && ranges.length === 2, 'live public ranges');
  validateWeights(ranges[0], support[0], state.board);
  validateWeights(ranges[1], support[1], state.board);
  requireData((ranges[0].length === 0) === (ranges[1].length === 0) &&
    (command.kind === 'act' || ranges[0].length > 0), 'live joint reach');
  validateWeights(opponentRange, support[otherSeat(hero)], opponentBlockers);
  requireData(opponentRange.length > 0, 'live conditioned opponent reach');
  validateSettlement(frame, game);
}
