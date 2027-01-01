'use client';

import { useSearchParams } from 'next/navigation';
import { LivePractice } from './LivePractice';

/** Links from a chart preselect the setup. They never launch a solve. */
export function LinkedPractice() {
  const params = useSearchParams();
  const depth = params.get('depth');
  const line = params.get('line');
  if ((depth === '100' || depth === '200') &&
      (line === 'single' || line === 'threeBet' || line === 'fourBet' || line === 'fiveBet')) {
    return <LivePractice key={depth + line} initial={{ depth: depth === '100' ? 100 : 200, line }} />;
  }
  return <LivePractice />;
}
