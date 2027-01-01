/* Run in the same origin as the production build, with its three Webpack
 * worker URLs. No benchmark globals are included in the application. */
globalThis.benchmarkDeepStudies = async function ({
  setupUrl, solverUrl, decisionUrl, setups, river, repeats = 1,
}) {
  if (globalThis.deepReport?.pending) throw new Error('A deep study benchmark is already running');
  const report = globalThis.deepReport = {
    schema: 'deep-hu-browser-v1', userAgent: navigator.userAgent,
    hardwareConcurrency: navigator.hardwareConcurrency, crossOriginIsolated,
    pending: true, rows: [], river: null,
  };
  async function run(url, message, limit, retain = false) {
    const start = performance.now();
    const worker = new Worker(url);
    let timer;
    try {
      const data = await new Promise((resolve, reject) => {
        timer = setTimeout(() => reject(new Error('Measurement limit exceeded')), limit);
        worker.onerror = e => reject(new Error(e.message || 'Worker failed'));
        worker.onmessageerror = () => reject(new Error('Message error'));
        worker.onmessage = ({ data }) => {
          if (data.kind === 'progress') return;
          if (data.kind === 'complete' || data.ok === true) resolve(data);
          else reject(new Error(data.reason || data.message || 'Unexpected worker reply'));
        };
        worker.postMessage(message);
      });
      const elapsedMs = performance.now() - start;
      if (!retain) worker.terminate();
      return { data, elapsedMs, worker };
    } catch (error) {
      worker.terminate();
      throw error;
    } finally {
      clearTimeout(timer);
    }
  }
  async function check(input) {
    const { data, elapsedMs } = await run(decisionUrl, { schemaVersion: 1, jobId: 1, input }, 30_000);
    if (data.gameKey !== input.snapshot.gameKey || data.strategyKey !== input.snapshot.strategyKey ||
        data.observations[0].snapshot.strategyKey !== data.strategyKey) throw new Error('Frozen strategy mismatch');
    return { elapsedMs, observations: data.observations };
  }
  try {
    for (let trial = 1; trial <= repeats; trial++) for (const setup of setups) {
      const row = { setup, trial, visible: !document.hidden };
      report.rows.push(row);
      let active;
      try {
        const prepared = await run(setupUrl, setup, 15_000);
        row.setupMs = prepared.elapsedMs;
        const { game, metadata } = prepared.data.result;
        row.metadata = metadata;
        const options = { targetPotFraction: 0.005, memoryBudgetBytes: (setup.support === 'full' || setup.support >= 128 ? 2 : 1) * 1024 ** 3 };
        active = await run(solverUrl, { schemaVersion: 1, jobId: 1, kind: 'start', game, options }, 120_000, true);
        const { snapshot, view, runtime } = active.data;
        if (!snapshot.quality.qualified || snapshot.quality.attainedPotFraction > 0.005 ||
            snapshot.strategyKey !== view.strategyKey || view.gameKey !== snapshot.gameKey) throw new Error('Missing qualified root');
        const comboKey = view.rows.reduce((best, next) => next.posteriorWeight > best.posteriorWeight ? next : best).comboKey;
        const request = { actor: game.toAct, comboKey, path: [] };
        Object.assign(row, { solveMs: active.elapsedMs, runtime, snapshot, request, options });
        row.check = await check({ ...request, game, options, snapshot, computeThreads: runtime.computeThreads,
          retainedMemoryBytes: Math.max(runtime.wasmMemoryBytes, runtime.allocatorPeakBytes) + 8 * 1024 * 1024 });
      } catch (error) {
        row.error = error.message;
      } finally {
        active?.worker.terminate();
        row.visible &&= !document.hidden;
      }
    }
    if (river) report.river = { input: river, ...await check(river) };
  } catch (error) {
    report.error = error.message;
  } finally {
    report.pending = false;
  }
};
