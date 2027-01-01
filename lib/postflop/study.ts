import { cardToStr, comboKey, parseCard, parseRange } from '@/lib/cards';
import type { ClassRow, ComboStrategy, NodeStrategy } from '@/lib/solver/strategy';
import { applyExpansionBatch, buildExpandedGame, EDITOR_GRID_CAP, type ExpansionSize } from './expansion';
import { prepareBettingMenu, type BettingMenu } from './menus';
import type { CoreAction, CoreSize, CoreState, PostflopGameSpec, RiverView } from './types';

export interface RiverDraft {
  board: number[]; oopRange: string; ipRange: string; pot: string; oopStack: string; ipStack: string;
  oopBet: string; ipBet: string; oopRaise: string; ipRaise: string;
  turnOopBet: string; turnIpBet: string; turnOopRaise: string; turnIpRaise: string;
  flopOopBet: string; flopIpBet: string; flopOopRaise: string; flopIpRaise: string;
  oopWager: string; ipWager: string; actor: '0' | '1'; oopActed: boolean; ipActed: boolean;
  lastFullRaise: string; raises: string; maxRaises: string; minBet: string; allIn: boolean;
}
export const initialRiverDraft: RiverDraft = {
  board: [51, 29, 0, 18, 36], oopRange: '99+,ATs+,KQs,AQo+', ipRange: '77+,ATs+,KJs+,QJs,AJo+,KQo',
  pot: '10', oopStack: '45', ipStack: '45', oopBet: '33%,75%,125%', ipBet: '33%,75%,125%',
  oopRaise: '100%', ipRaise: '100%', oopWager: '0', ipWager: '0', actor: '0',
  turnOopBet: '75%', turnIpBet: '75%', turnOopRaise: '100%', turnIpRaise: '100%',
  flopOopBet: '50%', flopIpBet: '50%', flopOopRaise: '100%', flopIpRaise: '100%',
  oopActed: false, ipActed: false, lastFullRaise: '1', raises: '0', maxRaises: '2', minBet: '1', allIn: true,
};
export type StudyStreet = 'flop' | 'turn' | 'river';
export const streetCards = { flop: 3, turn: 4, river: 5 } as const;
export function streetName(boardLength: number): string { return boardLength === 3 ? 'Flop' : boardLength === 4 ? 'Turn' : 'River'; }
/** Explicit opt-in example; never silently shrink a user's configured game. */
export function flopExample(): RiverDraft {
  return { ...initialRiverDraft, board: initialRiverDraft.board.slice(0,3), pot:'10',oopStack:'10',ipStack:'10',
    flopOopBet:'50%',flopIpBet:'50%',turnOopBet:'50%',turnIpBet:'50%',oopBet:'50%',ipBet:'50%',maxRaises:'1' };
}
export function fastFlopExample(): RiverDraft {
  // A 1.98bb open permits a raise to 11.94bb and a distinct 13bb shove.
  // Only the explicit example button loads these teaching ranges.
  return {
    ...flopExample(), pot: '6', oopStack: '13', ipStack: '13',
    oopRange: 'AhKh,9s9c:0.5,6s5s:0.2', ipRange: 'AhQh:0.4,KhKd,JsTs:0.75',
    flopOopBet: '33%,75%,125%', flopIpBet: '33%,75%,125%',
  };
}
export function pathEventLabel(path: string[], index: number, rootCards: number): string {
  const id=path[index];
  if (id.startsWith('card:')) return `${streetName(rootCards+path.slice(0,index+1).filter(p=>p.startsWith('card:')).length)} ${cardToStr(Number(id.slice(5)))}`;
  return id.startsWith('wager:') ? `Wager to ${Number(id.slice(6))/1000}bb` : id[0].toUpperCase()+id.slice(1);
}
export class StudyInputError extends Error {
  constructor(public readonly field: keyof RiverDraft, message: string) { super(message); }
}
function field<T>(key: keyof RiverDraft, read: () => T): T {
  try { return read(); } catch (error) { throw new StudyInputError(key, error instanceof Error ? error.message : String(error)); }
}
function chips(text: string, name: string): number {
  if (!/^\d+(?:\.\d{1,3})?$/.test(text.trim())) throw new Error(`${name}: enter nonnegative bb with at most three decimal places`);
  const value = Math.round(Number(text) * 1000);
  if (!Number.isSafeInteger(value)) throw new Error(`${name}: amount exceeds safe chip precision`);
  return value;
}
export function exactRange(text: string): PostflopGameSpec['ranges'][0] {
  if (text.trim().toLowerCase() === 'random') return Array.from({ length: 1326 }, (_, comboKey) => ({ comboKey, weight: 1 }));
  const result = new Map<number, number>();
  for (const token of text.trim().split(/[,\s]+/).filter(Boolean)) {
    const parts = token.split(':');
    if (parts.length > 2 || parts.length === 2 && (!/^(?:\d+(?:\.\d*)?|\.\d+)$/.test(parts[1]) || !Number.isFinite(Number(parts[1])) || Number(parts[1]) > 1)) throw new Error(`Invalid range weight: ${token}. Use 0..1`);
    const label = parts[0];
    const explicit = /^[2-9TJQKA][cdhs][2-9TJQKA][cdhs]$/i.test(label);
    const plain = /^([2-9TJQKA])([2-9TJQKA])([so])?$/i.exec(label);
    const validPlain = plain && (plain[1].toUpperCase() !== plain[2].toUpperCase() || !plain[3]);
    const validExpansion = /^([2-9TJQKA])\1\+$/i.test(label)
      || /^([2-9TJQKA])\1-([2-9TJQKA])\2$/i.test(label)
      || /^[2-9TJQKA][2-9TJQKA][so]\+$/i.test(label)
      || /^([2-9TJQKA])[2-9TJQKA]([so])-\1[2-9TJQKA]\2$/i.test(label);
    if (!explicit && !validPlain && !validExpansion) throw new Error(`Invalid range token: ${label}`);
    if (explicit && parseCard(label.slice(0, 2)) === parseCard(label.slice(2))) throw new Error('A private hand cannot contain the same card twice');
    const expanded = parseRange(token);
    if (!expanded.size) throw new Error(`Range token expands to no combinations: ${label}`);
    for (const [key, weight] of expanded) {
      if (result.has(key)) throw new Error(`Overlapping range entries at ${token}; specify each combo once`);
      result.set(key, weight);
    }
  }
  if (!result.size) throw new Error('Supply both private ranges');
  return [...result].map(([comboKey, weight]) => ({ comboKey, weight }));
}
function sizes(text: string): CoreSize[] {
  const tokens = text.trim() ? text.split(',').map(s => s.trim()) : [];
  if (tokens.length > EDITOR_GRID_CAP) throw new Error('The editor supports up to three regular sizes per grid, plus all-in');
  const parsed = tokens.map(token => {
    if (/^\d+(?:\.\d{1,2})?%$/.test(token)) {
      const basisPoints = Math.round(Number(token.slice(0, -1)) * 100);
      if (!Number.isSafeInteger(basisPoints) || basisPoints <= 0 || basisPoints > 1_000_000) throw new Error('Use a positive pot size up to 10,000%');
      return { kind: 'pot', basisPoints } as const;
    }
    if (/^\d+(?:\.\d{1,3})?bb$/.test(token)) {
      const amount = chips(token.slice(0, -2), 'Fixed raise-to');
      if (amount === 0) throw new Error('Fixed sizes must be positive');
      return { kind: 'to', chips: amount } as const;
    }
    throw new Error(`Invalid size ${token}: use 75% or a street-local target such as 8bb`);
  });
  const unique = new Set(parsed.map(size => size.kind === 'pot' ? `pot:${size.basisPoints}` : `to:${size.chips}`));
  if (unique.size !== parsed.length) throw new Error('Each regular size must be configured once');
  return parsed;
}
export function riverGame(draft: RiverDraft): PostflopGameSpec {
  if (![3, 4, 5].includes(draft.board.length) || new Set(draft.board).size !== draft.board.length || draft.board.some(c => !Number.isInteger(c) || c < 0 || c > 51)) throw new StudyInputError('board', 'Select three unique flop cards, four turn cards or five river cards');
  for (const key of ['raises', 'maxRaises'] as const) {
    if (key === 'maxRaises' && draft[key].trim() === '') continue;
    if (!/^\d+$/.test(draft[key]) || Number(draft[key]) > 65535) throw new StudyInputError(key, 'Raise counts must be nonnegative integers, at most 65535');
  }
  if (!['0', '1'].includes(draft.actor)) throw new StudyInputError('actor', 'Choose OOP or IP');
  const amount = (key: keyof RiverDraft, name: string) => field(key, () => chips(String(draft[key]), name));
  const minBet = amount('minBet', 'Minimum opening bet');
  if (minBet === 0) throw new StudyInputError('minBet', 'Minimum opening bet must be positive');
  const grid = (keys: [keyof RiverDraft, keyof RiverDraft, keyof RiverDraft, keyof RiverDraft]) => {
    const [a,b,c,d] = keys.map(key => field(key, () => sizes(String(draft[key]))));
    return { bets: [a,b] as [CoreSize[], CoreSize[]], raises: [c,d] as [CoreSize[], CoreSize[]] };
  };
  const river = () => grid(['oopBet','ipBet','oopRaise','ipRaise']);
  return { schemaVersion: 1, unitsPerBb: 1000, board: [...draft.board], potBeforeStreet: amount('pot', 'Pot'),
    stacks: [amount('oopStack', 'OOP stack'), amount('ipStack', 'IP stack')],
    streetBets: [amount('oopWager', 'OOP wager'), amount('ipWager', 'IP wager')],
    toAct: Number(draft.actor) as 0 | 1, acted: [draft.oopActed, draft.ipActed], lastFullRaise: amount('lastFullRaise', 'Last full raise'),
    raises: Number(draft.raises), ranges: [field('oopRange', () => exactRange(draft.oopRange)), field('ipRange', () => exactRange(draft.ipRange))],
    // Hidden turn-editor errors cannot block a river-only game. Retain M2's
    // unused-street defaults/identity for those river roots.
    betting: { minBet, maxRaises: draft.maxRaises.trim() === '' ? null : Number(draft.maxRaises), includeAllIn: draft.allIn,
      streets: [draft.board.length === 3 ? grid(['flopOopBet','flopIpBet','flopOopRaise','flopIpRaise']) : river(), draft.board.length <= 4 ? grid(['turnOopBet','turnIpBet','turnOopRaise','turnIpRaise']) : river(), river()] }, payoff: { kind: 'rake-free' } };
}
export function configuredStudyGame(
  draft: RiverDraft, street: StudyStreet, menu: BettingMenu, appliedExpansions: readonly ExpansionSize[] = [],
  expansionBatchSizes: readonly number[] = appliedExpansions.map(() => 1),
  adaptiveExpansionBatch: number | null = null,
) {
  if (draft.board.length !== streetCards[street]) {
    throw new StudyInputError('board', `Select ${streetCards[street]} ${street} board cards`);
  }
  const custom = riverGame(draft);
  const prepared = prepareBettingMenu(custom, menu);
  let game = prepared.game;
  let offset = 0;
  for (const [index, count] of expansionBatchSizes.entries()) {
    const batch = appliedExpansions.slice(offset, offset + count);
    if (count < 1 || batch.length !== count) throw new Error('Invalid audited size batch');
    if (index === adaptiveExpansionBatch) {
      game = applyExpansionBatch(game, batch, true);
    } else if (count === 1) {
      const [size] = batch;
      const grid = game.betting.streets[game.board.length - 3];
      const configured = (size.kind === 'bet' ? grid.bets : grid.raises)[size.actor];
      const revised = buildExpandedGame(game, batch);
      if (configured.length >= EDITOR_GRID_CAP || revised.additions.length !== 1 || !revised.actions.length) {
        throw new Error('An audited size is no longer available in the configured game');
      }
      game = revised.game;
    } else {
      game = applyExpansionBatch(game, batch);
    }
    offset += count;
  }
  if (offset !== appliedExpansions.length) throw new Error('Invalid audited size batch');
  return { ...prepared, custom, game };
}
/** Adds configuration, not an action to the old policy. A new solve is required. */
export function addStudySize(draft: RiverDraft, view: RiverView, text: string): Partial<RiverDraft> {
  if (view.state.phase !== 'decision' || view.state.toAct === null) throw new Error('Choose a decision before adding a size');
  const added = sizes(text);
  if (added.length !== 1) throw new Error('Add one size, such as 66% or 8bb');
  const p = view.state.toAct, raise = Math.max(...view.state.streetBets) > view.state.streetBets[p];
  const prefix = view.state.board.length === 3 ? 'flop' : view.state.board.length === 4 ? 'turn' : '';
  const seat = p === 0 ? 'oop' : 'ip';
  const key = `${prefix}${prefix ? seat[0].toUpperCase()+seat.slice(1) : seat}${raise ? 'Raise' : 'Bet'}` as keyof RiverDraft;
  const current = sizes(String(draft[key]));
  if (current.some(s => JSON.stringify(s) === JSON.stringify(added[0]))) throw new Error('This size is already configured');
  if (current.length >= EDITOR_GRID_CAP) throw new Error('This grid already has three regular sizes. Edit or replace one in Configure game');
  return { [key]: [String(draft[key]).trim(), text.trim()].filter(Boolean).join(',') };
}
export function actionLabel(action: CoreAction, units = 1000, state?: Pick<CoreState, 'streetBets' | 'stacks' | 'toAct'>): string {
  const amount = (value: number) => (value / units).toLocaleString('en-US', { maximumFractionDigits: 3 });
  if (action.target !== null) return `${action.allIn ? 'All-in' : action.kind === 'raise' ? 'Raise to' : 'Bet to'} ${amount(action.target)}bb`;
  if (action.kind === 'call' && state?.toAct !== null && state?.toAct !== undefined) return `Call ${amount(Math.min(Math.max(...state.streetBets) - state.streetBets[state.toAct], state.stacks[state.toAct]))}bb`;
  return action.kind[0].toUpperCase() + action.kind.slice(1);
}
export function riverStrategy(view: RiverView): NodeStrategy {
  const labels = view.actions.map(a => actionLabel(a, 1000, view.state));
  const groups = new Map<string, ComboStrategy[]>();
  const scale = Math.max(0, ...view.rows.map(r => r.posteriorWeight));
  for (const row of view.rows) {
    const hi = Math.floor((1 + Math.sqrt(1 + 8 * row.comboKey)) / 2), lo = row.comboKey - hi * (hi - 1) / 2;
    if (comboKey(hi, lo) !== row.comboKey) throw new Error('Invalid frozen combo identity');
    const a = cardToStr(hi)[0], b = cardToStr(lo)[0]; const label = a === b ? a + b : a + b + ((hi & 3) === (lo & 3) ? 's' : 'o');
    const combo: ComboStrategy = { card0: hi, card1: lo, weight: scale > 0 ? row.posteriorWeight / scale : 0,
      posteriorWeight: view.zeroReach ? null : row.posteriorWeight,
      actions: labels.map((action, i) => ({ action, freq: row.probabilities[i], ev: row.actionEvBb[i] })), ev: row.policyEvBb, equity: null };
    groups.set(label, [...(groups.get(label) ?? []), combo]);
  }
  const rows: ClassRow[] = [...groups].map(([label, combos]) => {
    const mass = combos.reduce((s, c) => s + c.weight, 0);
    const posteriorWeight = view.zeroReach ? null : combos.reduce((s, c) => s + (c.posteriorWeight ?? 0), 0);
    // Zero-reach rows retain the frozen frequencies, with an explicit equal-row
    // display aggregation; no nonexistent posterior or EV is invented.
    const weights = combos.map(c => mass > 0 ? c.weight / mass : 1 / combos.length);
    return { class: label, combos: mass, posteriorWeight, combos_data: combos,
      actions: labels.map((action, i) => ({ action, freq: combos.reduce((s, c, j) => s + c.actions[i].freq * weights[j], 0),
        ev: combos.every(c => c.actions[i].ev !== null) ? combos.reduce((s, c, j) => s + c.actions[i].ev! * weights[j], 0) : null })),
      ev: combos.every(c => c.ev !== null) ? combos.reduce((s, c, j) => s + c.ev! * weights[j], 0) : null };
  });
  return { title: `${view.state.toAct === 0 ? 'OOP' : 'IP'} · ${streetName(view.state.board.length)} · frozen average`, actions: labels, rows };
}
