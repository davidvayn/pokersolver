import type { RiverView } from './types';

/** Only an off-tree action/card may shorten a retained line. Corrupt data,
 * wrong identities and numerical failures must stop, not masquerade as edits. */
export function restoreStudyLine(read: (path: string[]) => RiverView, path: string[], restore = false): RiverView {
  if (path.length > 128) throw new Error('path: study line exceeds 128 events');
  for (let length = path.length; length >= 0; length--) {
    try { return read(path.slice(0, length)); }
    catch (error) {
      if (!restore || length === 0 || !/^(?:action|card):/.test(error instanceof Error ? error.message : String(error))) throw error;
    }
  }
  throw new Error('Unable to restore study root');
}
/** Keep the closest actual decision, not a later board paired with old rows.
 * The usual one-step action can reuse the preceding decision exactly. */
export function reviewStudyLine(read: (path: string[]) => RiverView, view: RiverView, cached: RiverView | null): RiverView | undefined {
  if (view.state.phase === 'decision') return undefined;
  for (let length = view.path.length-1; length >= 0; length--) {
    const path = view.path.slice(0,length);
    const previous = cached && cached.path.length === length && path.every((id,i) => id === cached.path[i]) ? cached : read(path);
    if (previous.state.phase === 'decision') return previous;
  }
  throw new Error('No decision precedes this study line');
}
