import type { RiverView } from './types';

/** Exact, session-local continuation cache. Pinning the full game and policy
 * also pins ranges, board, stacks and sizing rules. Only identical paths reuse
 * values; no approximate board/range matching or cross-policy reuse occurs.
 * The quota bounds UTF-16 key/payload storage, not total JS-engine heap bytes. */
export class FrozenViews {
  private entries = new Map<string, string>();
  private storedBytes = 0;
  constructor(
    private readonly gameKey: string,
    private readonly strategyKey: string,
    private readonly source: (strategy: string, path: string) => string,
    private readonly quotaBytes: number,
  ) {}

  read(strategy: string, path: string[]): RiverView {
    if (strategy !== this.strategyKey) throw new Error('strategy-key: cached policy is not current');
    const key = JSON.stringify(path);
    const cached = this.entries.get(key);
    if (cached !== undefined) {
      this.entries.delete(key); this.entries.set(key, cached);
      // Parsing gives callers isolated data, just as the uncached WASM seam did.
      return JSON.parse(cached);
    }
    const raw = this.source(strategy, key);
    const view: RiverView = JSON.parse(raw);
    if (view.gameKey !== this.gameKey || view.strategyKey !== strategy || JSON.stringify(view.path) !== key) {
      throw new Error('identity: frozen continuation did not match its requested game/policy/path');
    }
    const bytes = 2 * (key.length + raw.length);
    if (bytes <= this.quotaBytes) {
      while (this.storedBytes + bytes > this.quotaBytes) {
        const oldest = this.entries.keys().next().value!;
        this.storedBytes -= 2 * (oldest.length + this.entries.get(oldest)!.length);
        this.entries.delete(oldest);
      }
      this.entries.set(key, raw); this.storedBytes += bytes;
    }
    return view;
  }
}
