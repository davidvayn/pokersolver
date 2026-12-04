import { cardToStr, comboKey, parseCard, parseRange } from '@/lib/cards';
import type { ClassRow, ComboStrategy, NodeStrategy } from '@/lib/solver/client';
import type { CoreAction, CoreSize, CoreState, PostflopGameSpec, RiverView } from './types';

export interface RiverDraft {
  board: number[]; oopRange: string; ipRange: string; pot: string; oopStack: string; ipStack: string;
  oopBet: string; ipBet: string; oopRaise: string; ipRaise: string;
  turnOopBet: string; turnIpBet: string; turnOopRaise: string; turnIpRaise: string;
  flopOopBet: string; flopIpBet: string; flopOopRaise: string; flopIpRaise: string;
  oopWager: string; ipWager: string; actor: '0' | '1'; oopActed: boolean; ipActed: boolean;
  lastFullRaise: string; raises: string; maxRaises: string; allIn: boolean;
}
export const initialRiverDraft: RiverDraft = {
  board: [51, 29, 0, 18, 36], oopRange: '99+,ATs+,KQs,AQo+', ipRange: '77+,ATs+,KJs+,QJs,AJo+,KQo',
  pot: '10', oopStack: '45', ipStack: '45', oopBet: '33%,75%,125%', ipBet: '33%,75%,125%',
  oopRaise: '100%', ipRaise: '100%', oopWager: '0', ipWager: '0', actor: '0',
  turnOopBet: '75%', turnIpBet: '75%', turnOopRaise: '100%', turnIpRaise: '100%',
  flopOopBet: '50%', flopIpBet: '50%', flopOopRaise: '100%', flopIpRaise: '100%',
  oopActed: false, ipActed: false, lastFullRaise: '1', raises: '0', maxRaises: '2', allIn: true,
};
export type StudyStreet = 'flop' | 'turn' | 'river';
export const streetCards = { flop: 3, turn: 4, river: 5 } as const;
export function streetName(boardLength: number): string { return boardLength === 3 ? 'Flop' : boardLength === 4 ? 'Turn' : 'River'; }
/** Explicit opt-in example; never silently shrink a user's configured game. */
export function flopExample(): RiverDraft {
  return { ...initialRiverDraft, board: initialRiverDraft.board.slice(0,3), pot:'10',oopStack:'10',ipStack:'10',
    flopOopBet:'50%',flopIpBet:'50%',turnOopBet:'50%',turnIpBet:'50%',oopBet:'50%',ipBet:'50%',maxRaises:'1' };
}
export function pathEventLabel(path: string[], index: number, rootCards: number): string {
  const id=path[index];
  if (id.startsWith('card:')) return `${streetName(rootCards+path.slice(0,index+1).filter(p=>p.startsWith('card:')).length)} ${cardToStr(Number(id.slice(5)))}`;
  return id.startsWith('wager:') ? `Wager to ${Number(id.slice(6))/1000}bb` : id[0].toUpperCase()+id.slice(1);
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
  if (tokens.length > 3) throw new Error('The editor supports up to three regular sizes per grid, plus all-in');
  return tokens.map(token => {
    if (/^\d+(?:\.\d{1,2})?%$/.test(token)) return { kind: 'pot', basisPoints: Math.round(Number(token.slice(0, -1)) * 100) };
    if (/^\d+(?:\.\d{1,3})?bb$/.test(token)) return { kind: 'to', chips: chips(token.slice(0, -2), 'Fixed raise-to') };
    throw new Error(`Invalid size ${token}: use 75% or a street-local target such as 8bb`);
  });
}
export function riverGame(draft: RiverDraft): PostflopGameSpec {
  if (![3, 4, 5].includes(draft.board.length) || new Set(draft.board).size !== draft.board.length) throw new Error('Select three unique flop cards, four turn cards or five river cards');
  if (!/^\d+$/.test(draft.raises) || !/^\d+$/.test(draft.maxRaises) || Number(draft.maxRaises) > 65535) throw new Error('Raise counts must be nonnegative integers, at most 65535');
  const grid = () => ({ bets: [sizes(draft.oopBet), sizes(draft.ipBet)] as [CoreSize[], CoreSize[]], raises: [sizes(draft.oopRaise), sizes(draft.ipRaise)] as [CoreSize[], CoreSize[]] });
  const turnGrid = () => ({ bets: [sizes(draft.turnOopBet), sizes(draft.turnIpBet)] as [CoreSize[], CoreSize[]], raises: [sizes(draft.turnOopRaise), sizes(draft.turnIpRaise)] as [CoreSize[], CoreSize[]] });
  const flopGrid = () => ({ bets: [sizes(draft.flopOopBet), sizes(draft.flopIpBet)] as [CoreSize[], CoreSize[]], raises: [sizes(draft.flopOopRaise), sizes(draft.flopIpRaise)] as [CoreSize[], CoreSize[]] });
  return { schemaVersion: 1, unitsPerBb: 1000, board: draft.board, potBeforeStreet: chips(draft.pot, 'Pot'),
    stacks: [chips(draft.oopStack, 'OOP stack'), chips(draft.ipStack, 'IP stack')],
    streetBets: [chips(draft.oopWager, 'OOP wager'), chips(draft.ipWager, 'IP wager')],
    toAct: Number(draft.actor) as 0 | 1, acted: [draft.oopActed, draft.ipActed], lastFullRaise: chips(draft.lastFullRaise, 'Last full raise'),
    raises: Number(draft.raises), ranges: [exactRange(draft.oopRange), exactRange(draft.ipRange)],
    // Hidden turn-editor errors cannot block a river-only game. Retain M2's
    // unused-street defaults/identity for those river roots.
    betting: { minBet: 1000, maxRaises: Number(draft.maxRaises), includeAllIn: draft.allIn, streets: [draft.board.length === 3 ? flopGrid() : grid(), draft.board.length <= 4 ? turnGrid() : grid(), grid()] }, payoff: { kind: 'rake-free' } };
}
export function actionLabel(action: CoreAction, units = 1000, state?: CoreState): string {
  const amount = (value: number) => (value / units).toLocaleString('en-US', { maximumFractionDigits: 3 });
  if (action.target !== null) return `${action.allIn ? 'All-in' : action.kind === 'raise' ? 'Raise to' : 'Bet to'} ${amount(action.target)}bb`;
  if (action.kind === 'call' && state?.toAct !== null && state?.toAct !== undefined) return `Call ${amount(Math.min(Math.max(...state.streetBets) - state.streetBets[state.toAct], state.stacks[state.toAct]))}bb`;
  return action.kind[0].toUpperCase() + action.kind.slice(1);
}
export function riverStrategy(view: RiverView): NodeStrategy {
  const labels = view.actions.map(a => actionLabel(a, 1000, view.state));
  const groups = new Map<string, ComboStrategy[]>();
  for (const row of view.rows) {
    const hi = Math.floor((1 + Math.sqrt(1 + 8 * row.comboKey)) / 2), lo = row.comboKey - hi * (hi - 1) / 2;
    if (comboKey(hi, lo) !== row.comboKey) throw new Error('Invalid frozen combo identity');
    const a = cardToStr(hi)[0], b = cardToStr(lo)[0]; const label = a === b ? a + b : a + b + ((hi & 3) === (lo & 3) ? 's' : 'o');
    const combo: ComboStrategy = { card0: hi, card1: lo, weight: row.posteriorWeight,
      actions: labels.map((action, i) => ({ action, freq: row.probabilities[i], ev: row.actionEvBb[i] })), ev: row.policyEvBb, equity: null };
    groups.set(label, [...(groups.get(label) ?? []), combo]);
  }
  const rows: ClassRow[] = [...groups].map(([label, combos]) => {
    const mass = combos.reduce((s, c) => s + c.weight, 0);
    // Zero-reach rows retain the frozen frequencies, with an explicit equal-row
    // display aggregation; no nonexistent posterior or EV is invented.
    const weights = combos.map(c => mass > 0 ? c.weight / mass : 1 / combos.length);
    return { class: label, combos: mass, combos_data: combos,
      actions: labels.map((action, i) => ({ action, freq: combos.reduce((s, c, j) => s + c.actions[i].freq * weights[j], 0),
        ev: combos.every(c => c.actions[i].ev !== null) ? combos.reduce((s, c, j) => s + c.actions[i].ev! * weights[j], 0) : null })),
      ev: combos.every(c => c.ev !== null) ? combos.reduce((s, c, j) => s + c.ev! * weights[j], 0) : null };
  });
  return { title: `${view.state.toAct === 0 ? 'OOP' : 'IP'} · ${streetName(view.state.board.length)} · frozen average`, actions: labels, rows };
}
