// Load in an isolated browser module worker. Only one solver may train at a
// time. A full, independent check on both sessions is outside the timed region.
export function measureTrainingPair(sessions, { iterations, batch = 8, candidateFirst = false }) {
  if (![iterations, batch].every(n => Number.isSafeInteger(n) && n > 0)) {
    throw new RangeError('Specify a positive iteration count and batch size');
  }
  const names = ['baseline', 'candidate'];
  if (candidateFirst) names.reverse();
  const runs = [];
  const totalMs = { baseline: 0, candidate: 0 };
  for (let from = 0; from < iterations; from += batch) {
    const count = Math.min(iterations - from, batch);
    const run = { from, count, first: names[0] };
    for (const name of names) {
      const session = sessions[name];
      const start = performance.now();
      session.step(count);
      run[name] = performance.now() - start;
      totalMs[name] += run[name];
    }
    names.reverse();
    runs.push(run);
  }

  const snapshots = {};
  for (const name of names) snapshots[name] = JSON.parse(sessions[name].check());
  const { baseline, candidate } = snapshots;
  if (baseline.gameKey !== candidate.gameKey ||
    baseline.iterations !== iterations || candidate.iterations !== iterations) {
    throw new Error('Incompatible games or update counts');
  }
  return {
    runs, totalMs, snapshots,
    identical: JSON.stringify(baseline) === JSON.stringify(candidate),
  };
}

export async function compareTraining({ baselineUrl, candidateUrl, threads, request, ...options }) {
  if (!globalThis.crossOriginIsolated || !Number.isSafeInteger(threads) || threads < 2) {
    throw new Error('Use a cross-origin isolated worker and at least two solver threads');
  }
  const baseline = await import(baselineUrl);
  const candidate = await import(candidateUrl);
  if (baseline === candidate) throw new Error('Provide distinct package URLs for independent thread pools');
  const sessions = {};
  const input = JSON.stringify(request);
  try {
    for (const [name, pkg] of Object.entries({ baseline, candidate })) {
      await pkg.default();
      await pkg.initThreadPool(threads - 1);
      sessions[name] = new pkg.RiverSession(input);
    }
    return measureTrainingPair(sessions, options);
  } finally {
    for (const session of Object.values(sessions)) session.free();
  }
}
