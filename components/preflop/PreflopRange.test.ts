import { createElement } from 'react';
import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it } from 'vitest';
import { PreflopRange } from './PreflopRange';

const fold = { color: 'rgb(var(--fold))', label: 'Fold' };
const raise = { color: 'rgb(var(--raise))', label: 'Raise to 25 bb' };

const chart = {
  title: 'BTN / SB · Facing a 3-bet',
  strategy: {
    AA: [{ ...fold, fraction: 1 }],
    AKs: [{ ...fold, fraction: 0.25 }, { ...raise, fraction: 0.75 }],
  },
  summary: [],
};

describe('PreflopRange', () => {
  it('distinguishes modeled hands outside the range from hands that fold', () => {
    const html = renderToStaticMarkup(
      createElement(PreflopRange, {
        ...chart,
        reach: { AA: 1, AKs: 0.3 },
      })
    );

    expect(html).toContain('aria-label="AA - Fold 100%, range weight 100%"');
    expect(html).toContain('aria-label="AKs - Fold 25%, Raise to 25 bb 75%, range weight 30%"');
    expect(html).toContain('width:7.5%');
    expect(html).toContain(`width:${0.3 * 0.75 * 100}%`);
    expect(html).toContain(
      'aria-label="72o - This hand is outside the range after earlier actions."'
    );
    expect(html).toContain(
      'Earlier actions by this seat keep this hand 30% of the time.'
    );
  });

  it('retains implicit folds in the reference library', () => {
    const html = renderToStaticMarkup(createElement(PreflopRange, chart));

    expect(html).toContain('aria-label="72o - Fold 100%"');
  });
});
