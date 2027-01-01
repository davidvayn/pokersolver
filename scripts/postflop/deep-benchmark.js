/* Run on the production origin. Each case gets a fresh pair of workers.
 * The first response to a check must use the same frozen full-range policy. */
globalThis.benchmarkDeepStudies = async function ({ setupUrl, solverUrl, setups, repeats = 1 }) {
  if (globalThis.deepReport?.pending) throw new Error('A deep study benchmark is already running');
  const report = globalThis.deepReport = {
    schema: 'deep-hu-full-range-v2', userAgent: navigator.userAgent,
    hardwareConcurrency: navigator.hardwareConcurrency, crossOriginIsolated,
    pending: true, rows: [],
  };
  async function request(worker, message, limit, expected) {
    let timer;
    try {
      return await new Promise((resolve, reject) => {
        timer = setTimeout(() => reject(new Error('Measurement limit exceeded')), limit);
        worker.onerror = e => reject(new Error(e.message || 'Worker failed'));
        worker.onmessageerror = () => reject(new Error('Message error'));
        worker.onmessage = ({ data }) => {
          if (data.kind === 'progress') {
            report.progress = { iterations: data.iterations, elapsedMs: performance.now() - started };
            if (data.snapshot) report.progress.quality = data.snapshot.quality;
          } else if (expected ? data.kind === expected : data.ok === true) resolve(data);
          else reject(new Error(data.reason || data.message || 'Unexpected worker reply'));
        };
        worker.postMessage(message);
      });
    } finally {
      clearTimeout(timer);
    }
  }
  let started;
  try {
    if (!crossOriginIsolated) throw new Error('Cross-origin isolation is required');
    for (let trial = 1; trial <= repeats; trial++) for (const setup of setups) {
      const row = { setup, trial, visible: !document.hidden };
      report.rows.push(row);
      const visibility = () => { if (document.hidden) row.visible = false; };
      document.addEventListener('visibilitychange', visibility);
      let worker;
      try {
        started = performance.now();
        worker = new Worker(setupUrl);
        const { result } = await request(worker, setup, 15_000);
        row.setupMs = performance.now() - started;
        worker.terminate();
        const { game, metadata, hero } = result;
        if ('seed' in metadata || 'support' in metadata || game.ranges.some((range, seat) =>
          range.length !== metadata.availableCombos[seat] || range.length !== metadata.usedCombos[seat] ||
          range.some(hand => !(hand.weight > 0)))) throw new Error('Incomplete chart support');
        const options = { targetPotFraction: 0.005, memoryBudgetBytes: 2 * 1024 ** 3 };
        Object.assign(row, { game, metadata, hero, options });
        started = performance.now();
        worker = new Worker(solverUrl);
        const { snapshot, view, runtime } = await request(worker,
          { schemaVersion: 1, jobId: 1, kind: 'start', game, options }, 900_000, 'complete');
        Object.assign(row, { solveMs: performance.now() - started, runtime, snapshot, view });
        const { quality, strategyKey, gameKey } = snapshot;
        if (!quality.qualified || quality.requestedPotFraction !== options.targetPotFraction ||
            !(quality.nashConvBb <= quality.startingPotBb * options.targetPotFraction) ||
            strategyKey !== view.strategyKey || gameKey !== view.gameKey) throw new Error('Missing qualified root');
        const mark = performance.now();
        const reply = await request(worker, { schemaVersion: 1, jobId: 1, kind: 'view', strategyKey,
          path: ['check'], requestId: 1, restore: false }, 30_000, 'view');
        if (strategyKey !== reply.view.strategyKey || gameKey !== reply.view.gameKey) throw new Error('Strategy mismatch');
        Object.assign(row, { navigationMs: performance.now() - mark, afterCheck: reply.view });
      } catch (error) {
        row.error = error.message;
      } finally {
        worker?.terminate();
        document.removeEventListener('visibilitychange', visibility);
        delete report.progress;
      }
    }
  } catch (error) {
    report.error = error.message;
  } finally {
    report.pending = false;
  }
};
