/* Run on the production origin. Each timed solve starts a fresh solver worker. */
globalThis.benchmarkExpandedSpeed = async function ({ solverUrl, sourceReceipt, fixtures, repeats, timeoutMs, initialization }) {
  if (globalThis.expandedSpeedReport?.pending) throw new Error('An expanded speed benchmark is already running');
  const report = globalThis.expandedSpeedReport = {
    schema: 'postflop-expanded-speed-v1', sourceReceipt, solverUrl, repeats, timeoutMs,
    userAgent: navigator.userAgent, hardwareConcurrency: navigator.hardwareConcurrency, crossOriginIsolated,
    pending: true, fixtures: fixtures.map(({ game, options, ...fixture }) => fixture), rows: [],
  };
  const same = (a, b) => a.length === b.length && a.every((value, index) => value === b[index]);
  const close = (actual, expected) => Number.isFinite(actual) && Math.abs(actual - expected) <= 1e-10 * Math.abs(expected);
  const key = value => typeof value === 'string' && /^[a-f0-9]{64}$/.test(value);
  function requireData(condition, message) {
    if (!condition) throw new Error(message);
  }

  async function request(worker, message, expected, limit, progress) {
    let timer;
    try {
      return await new Promise((resolve, reject) => {
        timer = setTimeout(() => reject(new Error(`${expected} reply timed out after ${limit} ms`)), limit);
        worker.onerror = event => reject(new Error(event.message || 'Worker failed'));
        worker.onmessageerror = () => reject(new Error('Worker response could not be read'));
        worker.onmessage = ({ data }) => {
          if (data?.schemaVersion !== 1 || data.jobId !== message.jobId) reject(new Error('Unexpected worker envelope'));
          else if (data.kind === 'progress' && progress) progress(data);
          else if (data.kind === expected) resolve(data);
          else reject(new Error(data.message || data.reason || `Unexpected worker reply ${data.kind}`));
        };
        worker.postMessage(message);
      });
    } finally {
      clearTimeout(timer);
      worker.onmessage = worker.onerror = worker.onmessageerror = null;
    }
  }

  function verifyQualification(fixture, reply) {
    const { game, expectedGameKey, options } = fixture;
    const { gameKey, snapshot, runtime } = reply;
    const { quality } = snapshot;
    const pot = (game.potBeforeStreet + game.streetBets[0] + game.streetBets[1]) / game.unitsPerBb;
    const target = pot * options.targetPotFraction;
    const gains = quality.profileValueBb.map((value, seat) => Math.max(0, quality.bestResponseValueBb[seat] - value));
    requireData(gameKey === expectedGameKey && snapshot.gameKey === expectedGameKey && key(snapshot.strategyKey) &&
      snapshot.algorithm.startsWith('exact-flop-turn-river-'), 'Qualified snapshot game or policy mismatch');
    if (initialization) requireData(snapshot.algorithm === `exact-flop-turn-river-weighted-dcfr-${initialization}-v1`,
      `Expected ${initialization} initialization followed by DCFR`);
    requireData(quality.qualified && quality.startingPotBb === pot && quality.requestedTargetBb === target &&
      quality.requestedPotFraction === options.targetPotFraction && options.targetPotFraction === 0.005 &&
      same(quality.responseGainBb, gains) && quality.nashConvBb === gains[0] + gains[1] &&
      quality.nashConvBb <= target && quality.attainedPotFraction === quality.nashConvBb / pot &&
      quality.exploitabilityBb === quality.nashConvBb / 2, 'Missing precise 0.5% qualification');
    requireData(Number.isSafeInteger(snapshot.estimatedPeakBytes) && snapshot.estimatedPeakBytes > 0 &&
      snapshot.estimatedPeakBytes <= options.memoryBudgetBytes && Number.isSafeInteger(runtime.allocatorPeakBytes) &&
      runtime.allocatorPeakBytes <= options.memoryBudgetBytes, 'Worker exceeded its memory budget');
  }

  function checkedRows(game, snapshot, view, seat, path) {
    const { state, actions, rows } = view;
    requireData(view.gameKey === snapshot.gameKey && view.strategyKey === snapshot.strategyKey && same(view.path, path) &&
      state.phase === 'decision' && state.toAct === seat && same(state.board, [...game.board].sort((a, b) => a - b)) &&
      same(state.stacks, game.stacks) && same(state.streetBets, game.streetBets) && state.potBeforeStreet === game.potBeforeStreet &&
      state.lastFullRaise === game.lastFullRaise && state.raises === game.raises && same(state.acted, [seat === 1, false]),
    'Mismatched frozen flop view');
    const byKey = new Map(rows.map(row => [row.comboKey, row]));
    requireData(rows.length === game.ranges[seat].length && byKey.size === rows.length &&
      game.ranges[seat].every(row => byKey.has(row.comboKey)), 'Mismatched exact combo support');
    requireData(rows.every(row => row.probabilities.length === actions.length && row.probabilities.every(p => p >= 0 && p <= 1) &&
      Math.abs(1 - row.probabilities.reduce((sum, p) => sum + p, 0)) <= snapshot.quality.probabilityResidual + 4 * Number.EPSILON),
    'Mismatched frozen probabilities');
    return byKey;
  }

  function verifyCheck(game, snapshot, view, afterCheck) {
    const oop = checkedRows(game, snapshot, view, 0, []);
    const ip = checkedRows(game, snapshot, afterCheck, 1, ['check']);
    const action = view.actions.findIndex(action => action.id === 'check' && action.kind === 'check');
    requireData(action >= 0, 'Root check is unavailable');
    const holdings = game.ranges.map(range => range.map(({ comboKey, weight }) => {
      const high = Math.floor((1 + Math.sqrt(1 + 8 * comboKey)) / 2);
      const low = comboKey - high * (high - 1) / 2;
      return { comboKey, weight, high, low };
    }));
    const checkedMass = new Float64Array(holdings[1].length);
    const rootJoint = holdings[0].map(a => {
      const checked = a.weight * oop.get(a.comboKey).probabilities[action];
      let compatible = 0;
      for (const [index, b] of holdings[1].entries()) {
        if (a.high === b.high || a.high === b.low || a.low === b.high || a.low === b.low) continue;
        compatible += b.weight;
        checkedMass[index] += checked;
      }
      return a.weight * compatible;
    });
    const afterJoint = holdings[1].map(({ weight }, index) => weight * checkedMass[index]);
    const rootTotal = rootJoint.reduce((sum, mass) => sum + mass, 0);
    const checkTotal = afterJoint.reduce((sum, mass) => sum + mass, 0);
    requireData(rootTotal > 0 && !view.zeroReach && close(view.reachProbability, 1) &&
      afterCheck.zeroReach === (checkTotal === 0) && close(afterCheck.reachProbability, checkTotal / rootTotal), 'Mismatched exact check reach');
    requireData(holdings[0].every(({ comboKey }, index) => close(oop.get(comboKey).posteriorWeight, rootJoint[index] / rootTotal)) &&
      holdings[1].every(({ comboKey }, index) => close(ip.get(comboKey).posteriorWeight, checkTotal ? afterJoint[index] / checkTotal : 0)),
    'Mismatched blocker-conditioned weights');
  }

  try {
    requireData(crossOriginIsolated, 'Cross-origin isolation is required');
    requireData(initialization === undefined || initialization === 'learned' || initialization === 'conditioned',
      'Unknown benchmark initialization');
    for (let trial = 1; trial <= repeats; trial++) for (const fixture of fixtures) {
      const { caseId, game, options } = fixture;
      const jobId = report.rows.length + 1;
      const row = { caseId, trial, visible: !document.hidden, options };
      report.rows.push(row);
      const visibility = () => { if (document.hidden) row.visible = false; };
      document.addEventListener('visibilitychange', visibility);
      let worker;
      const started = performance.now();
      try {
        report.progress = { caseId, trial, stage: 'solve', iterations: 0, elapsedMs: 0 };
        worker = new Worker(solverUrl);
        const reply = await request(worker, { schemaVersion: 1, kind: 'start', jobId, game, options, ...(initialization && { initialization }) }, 'complete', timeoutMs,
          data => {
            report.progress = { caseId, trial, stage: 'solve', iterations: data.iterations,
              elapsedMs: performance.now() - started, quality: data.snapshot?.quality, runtime: data.runtime };
          });
        const { snapshot, view, runtime } = reply;
        Object.assign(row, { solveMs: performance.now() - started, snapshot, view, runtime });
        verifyQualification(fixture, reply);
        report.progress = { caseId, trial, stage: 'after check', iterations: snapshot.iterations, elapsedMs: row.solveMs };
        const beforeCheck = performance.now();
        const afterCheck = await request(worker, { schemaVersion: 1, kind: 'view', jobId, strategyKey: snapshot.strategyKey,
          requestId: 1, path: ['check'], restore: false }, 'view', 90_000);
        row.navigationMs = performance.now() - beforeCheck;
        row.afterCheck = afterCheck.view;
        requireData(afterCheck.gameKey === snapshot.gameKey && afterCheck.requestId === 1, 'Mismatched check reply');
        verifyCheck(game, snapshot, view, row.afterCheck);
        requireData(row.visible, 'Benchmark tab left the foreground');
      } catch (error) {
        row.error = error.message;
        row.failedStage = report.progress?.stage;
        row.elapsedMs = performance.now() - started;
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
  return report;
};
