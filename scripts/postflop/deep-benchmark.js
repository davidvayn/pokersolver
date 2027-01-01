/* Run on the production origin. Each case gets a fresh pair of workers.
 * The first response to a check must use the same frozen full-range policy. */
globalThis.benchmarkDeepStudies = async function ({ setupUrl, solverUrl, setups, expanded = false, repeats = 1 }) {
  if (globalThis.deepReport?.pending) throw new Error('A deep study benchmark is already running');
  const report = globalThis.deepReport = {
    schema: expanded ? 'deep-hu-expanded-v3' : 'deep-hu-full-range-v2', userAgent: navigator.userAgent,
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
            report.progress = { ...report.progress, iterations: data.iterations, elapsedMs: performance.now() - started };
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
    for (let trial = 1; trial <= repeats; trial++) for (const input of setups) {
      const setup = expanded ? { ...input, expanded: true } : input;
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
        if ((metadata.expanded === true) !== expanded || expanded && game.betting.maxRaises !== 1) {
          throw new Error('Unexpected chart betting mode');
        }
        const options = { targetPotFraction: 0.005,
          memoryBudgetBytes: expanded && setup.line === 'single' ? 4_000_000_000 : 2 * 1024 ** 3 };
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
        let nextId = 0;
        async function navigate(path) {
          const requestId = ++nextId;
          const reply = await request(worker, { schemaVersion: 1, jobId: 1, kind: 'view', strategyKey,
            path, requestId, restore: false }, 90_000, 'view');
          const v = reply.view;
          if (strategyKey !== v.strategyKey || gameKey !== v.gameKey || requestId !== reply.requestId ||
              JSON.stringify(path) !== JSON.stringify(v.path)) throw new Error('Frozen view mismatch');
          return v;
        }
        const mark = performance.now();
        const afterCheck = await navigate(['check']);
        row.navigationMs = performance.now() - mark;
        if (expanded) {
          // Record every nonjam flop decision on both sides, including the
          // responses to each legal regular raise. No additional training.
          const actionViews = row.actionViews = [afterCheck];
          for (const opening of [view, afterCheck]) {
            for (const bet of opening.actions.filter(a => a.kind === 'bet' && !a.allIn)) {
              const facingBet = await navigate([...opening.path, bet.id]);
              actionViews.push(facingBet);
              for (const raise of facingBet.actions.filter(a => a.kind === 'raise' && !a.allIn)) {
                actionViews.push(await navigate([...facingBet.path, raise.id]));
              }
            }
          }
          row.allViewsMs = performance.now() - mark;
          if (!actionViews.some(v => v.actions.some(a => a.kind === 'raise' && !a.allIn))) {
            throw new Error('Expanded flop has no regular raises');
          }
        } else row.afterCheck = afterCheck;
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
