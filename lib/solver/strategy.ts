/** Shared, engine-independent read model for range and exact-combo inspection.
 * Null EV/equity means unavailable, never a fabricated zero. Qualification and
 * units belong to the producing engine, not to this display representation.
 */
export interface ActionStrategy {
  action: string;
  freq: number;
  ev: number | null;
}

export interface ComboStrategy {
  card0: number;
  card1: number;
  weight: number;
  actions: ActionStrategy[];
  ev: number | null;
  equity: number | null;
}

export interface ClassRow {
  class: string;
  combos: number;
  actions: ActionStrategy[];
  combos_data?: ComboStrategy[];
  ev?: number | null;
}

export interface NodeStrategy {
  title: string;
  actions: string[];
  rows: ClassRow[];
}
