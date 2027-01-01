'use client';
import { useState } from 'react';
import dynamic from 'next/dynamic';
import { RiverWorkspace } from './RiverWorkspace';
const SolverStudyWorkspace = dynamic(() => import('./SolverStudyWorkspace').then((m) => m.SolverStudyWorkspace), {
  loading: () => (
    <p role="status" className="text-sm text-muted">
      Loading the existing full-hand study…
    </p>
  ),
});

export function SolverModeWorkspace() {
  const [mode, setMode] = useState<'river' | 'full-hand'>('river');
  const modes = (
    <nav aria-label="Study engine" className="flex gap-4">
      {(['river', 'full-hand'] as const).map((value) => (
        <button
          key={value}
          type="button"
          aria-label={value === 'river' ? 'Postflop study' : 'Full-hand study'}
          aria-pressed={mode === value}
          onClick={() => setMode(value)}
          className={`min-h-11 border-b-2 text-sm font-medium focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent ${mode === value ? 'border-accent text-fg' : 'border-transparent text-muted hover:text-fg'}`}
        >
          {value === 'river' ? 'Postflop' : 'Full-hand'}<span className="hidden sm:inline"> study</span>
        </button>
      ))}
    </nav>
  );
  return mode === 'river' ? (
    <RiverWorkspace modes={modes} />
  ) : (
    <div className="min-w-0 space-y-2">
      {modes}
      <SolverStudyWorkspace />
    </div>
  );
}
