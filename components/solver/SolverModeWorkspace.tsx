'use client';
import { useState } from 'react';
import dynamic from 'next/dynamic';
import { RiverWorkspace } from './RiverWorkspace';
const SolverStudyWorkspace = dynamic(() => import('./SolverStudyWorkspace').then(m => m.SolverStudyWorkspace), {
  loading: () => <p role="status" className="text-sm text-muted">Loading the existing full-hand study…</p>,
});

export function SolverModeWorkspace() {
  const [mode, setMode] = useState<'river' | 'full-hand'>('river');
  return <div className="min-w-0 space-y-4">
    <nav aria-label="Study engine" className="flex flex-wrap gap-2">
      {(['river', 'full-hand'] as const).map(value => <button key={value} type="button" aria-pressed={mode === value} onClick={() => setMode(value)} className={`min-h-11 rounded border border-border px-4 text-sm focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent ${mode === value ? 'bg-accent text-accent-fg' : 'bg-surface text-fg'}`}>{value === 'river' ? 'General postflop solver' : 'Existing full-hand study'}</button>)}
    </nav>
    {mode === 'river' ? <RiverWorkspace /> : <SolverStudyWorkspace />}
  </div>;
}
