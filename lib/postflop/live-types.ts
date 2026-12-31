import type { CoreAction, CoreState } from './types';

export interface LiveWeight { comboKey: number; weight: number }
export type LiveSeat = 0 | 1;
export type LiveCommand =
  | { kind: 'deal'; hero: LiveSeat; path: string[]; heroKey?: number }
  | { kind: 'act'; actionId: string; path: string[] };

export interface LiveFeedback {
  path: string[];
  board: number[];
  choice: string;
  actions: Array<{ action: CoreAction; probability: number; evBb: number | null }>;
  policyEvBb: number | null;
  bestEvBb: number | null;
  lossBb: number | null;
}

/** The sampled opponent stays in the worker until a showdown. The hand starts
 * at startPath in the original, qualified study. All EVs use its root basis. */
export interface LiveFrame {
  hero: LiveSeat;
  heroKey: number;
  opponentKey: number | null;
  startPath: string[];
  path: string[];
  state: CoreState;
  actions: CoreAction[];
  ranges: [LiveWeight[], LiveWeight[]];
  opponentRange: LiveWeight[];
  feedback: LiveFeedback[];
  settlement: { winner: LiveSeat | null; netChips: [number, number] } | null;
}
