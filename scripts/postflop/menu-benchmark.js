// Load after browser-benchmark.js in an isolated foreground production tab.
// Poll postflopMenuReport.results and persist new rows while this runs.
globalThis.postflopMenuSchedule = function (ids, rounds = 1) {
  const jobs = [];
  for (let round = 0; round < rounds; ++round) {
    const order = round % 2 ? [...ids].reverse() : ids;
    for (const id of order) {
      const targets = (round + ids.indexOf(id)) % 2 ? [0.005, 0.02] : [0.02, 0.005];
      for (const targetPotFraction of targets) jobs.push({ id, round, targetPotFraction });
    }
  }
  return jobs;
};

globalThis.postflopMenuBenchmark = async function ({ workerUrl, fixtures, jobs, limitMs = 15000 }) {
  if (globalThis.postflopMenuReport?.pending) throw new Error('Menu trials already running');
  const byId = new Map(fixtures.map(fixture => [fixture.id, fixture]));
  if (!jobs.length || jobs.some(job => !byId.has(job.id))) throw new Error('Missing menu fixture');
  const report = globalThis.postflopMenuReport = {
    schema: 'postflop-menu-trials-v1', workerUrl, limitMs, memoryBudgetBytes: 2_000_000_000,
    userAgent: navigator.userAgent, hardwareConcurrency: navigator.hardwareConcurrency,
    crossOriginIsolated, results: [], pending: null, complete: false,
  };
  try {
    for (const job of jobs) {
      report.pending = job;
      const options = { targetPotFraction: job.targetPotFraction, memoryBudgetBytes: report.memoryBudgetBytes };
      await globalThis.postflopBrowserBenchmark({
        workerUrl, fixtures: [byId.get(job.id)], options, limitMs, navigation: true,
      });
      const [result] = globalThis.postflopBenchmarkReport.results;
      if (result.id !== job.id) throw new Error('Mismatched measurement');
      report.results.push({ ...result, ...job });
    }
    report.complete = true;
  } catch (error) {
    report.error = String(error);
    throw error;
  } finally {
    report.pending = null;
  }
};
