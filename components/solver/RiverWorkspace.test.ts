import { createElement } from 'react';
import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it, vi } from 'vitest';
import { RiverWorkspace } from './RiverWorkspace';

describe('general study initial rendering',()=>{
  it('renders all inputs without a browser, worker, model request or fabricated result',()=>{
    const fetch=vi.fn(()=>{throw Error('unexpected model request');});vi.stubGlobal('fetch',fetch);
    try {
      const html=renderToStaticMarkup(createElement(RiverWorkspace));
      for(const label of ['Starting board','Starting street','OOP weighted range','IP weighted range','Pot before current wagers','OOP stack behind','IP stack behind','Minimum opening bet','Maximum raises','Current betting state','River OOP bets','River IP raises','NashConv target','Explicit working-memory budget','Betting menu','Custom','Effective betting sizes','Solve preview'])expect(html).toContain(label);
      expect(html).not.toContain('Qualified for this configured');expect(html).not.toContain('Run expanded-tree audit');expect(html).not.toContain('hu-20bb-v102');expect(fetch).not.toHaveBeenCalled();
    } finally { vi.unstubAllGlobals(); }
  });
});
