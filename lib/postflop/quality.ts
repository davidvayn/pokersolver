/** A stopping tolerance, never a different betting tree or continuation model.
 * The core/audit default stays at 0.5%; only a new interactive study starts fast. */
export const DEFAULT_STUDY_TARGET = 0.02;
export const STUDY_QUALITY_PRESETS = [
  { value: '0.02', label: 'Quick study · 2% of starting pot' },
  { value: '0.01', label: 'Balanced · 1% of starting pot' },
  { value: '0.005', label: 'Standard · 0.5% of starting pot' },
  { value: '0.001', label: 'Detailed · 0.1% of starting pot' },
  { value: '0.0001', label: 'Fine · 0.01% of starting pot' },
];

/** Avoid stepping straight from 8 to 32 on rapidly converging large trees.
 * A check freezes/evaluates the actual policy; it cannot change training or
 * relax the requested target. Keep later checks bounded to amortize BR work. */
export function shouldCheckPolicy(iteration: number, largeTree = false): boolean {
  // On multi-million-cell layouts these full response/hash traversals cost
  // seconds. Spend the first 12 updates training, rather than certifying two
  // transient opening averages. No policy is served during that warm-up.
  if (largeTree && iteration < 12) return false;
  if (largeTree && iteration === 12) return true;
  return iteration === 1 || iteration === 8 || iteration === 16 || iteration === 24
    || iteration === 32 || iteration === 48 || (iteration >= 64 && iteration % 32 === 0);
}
