/** Compact bb display; presentation rounding must never change engine amounts. */
export function solverAmount(value: number): string {
  return Number(value.toFixed(2)).toString();
}
