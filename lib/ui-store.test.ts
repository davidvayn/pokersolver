import { beforeEach, describe, expect, it } from 'vitest';
import { useUi } from '@/lib/ui-store';

describe('UI settings', () => {
  beforeEach(() => {
    useUi.setState({ settingsOpen: false });
  });

  it('opens, closes and toggles the shared settings panel', () => {
    expect(useUi.getState().settingsOpen).toBe(false);
    useUi.getState().openSettings();
    expect(useUi.getState().settingsOpen).toBe(true);
    useUi.getState().closeSettings();
    expect(useUi.getState().settingsOpen).toBe(false);
    useUi.getState().toggleSettings();
    expect(useUi.getState().settingsOpen).toBe(true);
    useUi.getState().toggleSettings();
    expect(useUi.getState().settingsOpen).toBe(false);
  });
});
