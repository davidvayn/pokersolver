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
  /** Relative weight, scaled so the heaviest combo at this decision has weight 1. */
  weight: number;
  /** Share of the actor's range at this decision. Null at zero reach. */
  posteriorWeight?: number | null;
  actions: ActionStrategy[];
  hiddenActionFrequency?: number;
  ev: number | null;
  equity: number | null;
}

export interface ClassRow {
  class: string;
  combos: number;
  posteriorWeight?: number | null;
  actions: ActionStrategy[];
  hiddenActionFrequency?: number;
  combos_data?: ComboStrategy[];
  ev?: number | null;
}

export interface NodeStrategy {
  title: string;
  actions: string[];
  rows: ClassRow[];
}
