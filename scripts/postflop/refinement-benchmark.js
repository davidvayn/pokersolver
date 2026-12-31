// Evaluate expansion-browser-source.mjs output and then this script in the
// same foreground /solver tab. Pass this build's emitted app worker URL.
// Pass adaptive: true to opt into the worker's experimental audit path.
(() => {
  const defaultFixtureIds = ['flop-100bb-32', 'river-broad'];
  const fixtureIds = [...defaultFixtureIds, 'flop-100bb-64', 'flop-100bb-128'];
  const defaultMemoryBudgetBytes = 2_000_000_000;

  function exchange(worker, request, limitMs, pending, started = performance.now()) {
    return new Promise(resolve => {
      const finish = (status, reply, reason) => {
        const delivered = performance.now();
        clearTimeout(timer);
        worker.onmessage = worker.onerror = worker.onmessageerror = null;
        resolve({ status, reply, reason, elapsedMs: delivered - started, delivered, last: pending.last });
      };
      const timer = setTimeout(() => finish('measurement-limit'), limitMs);
      worker.onerror = event => finish('worker-error', undefined, event.message);
      worker.onmessageerror = () => finish('worker-error', undefined, 'Worker message could not be decoded');
      worker.onmessage = ({ data }) => {
        if (data?.schemaVersion !== 1 || data.jobId !== request.jobId || data.requestId !== request.requestId) {
          finish('invalid-identity', data);
          return;
        }
        if (data.kind === 'progress' || data.kind === 'audit-progress') {
          const checkpoint = data.checkpoint ?? data.snapshot;
          pending.last = {
            iterations: data.iterations,
            checkedAt: checkpoint?.iterations ?? pending.last?.checkedAt,
            quality: checkpoint?.quality ?? pending.last?.quality,
            gameKey: data.expandedGameKey ?? data.gameKey,
            runtime: data.runtime,
          };
        } else if (data.kind === 'error' || data.kind === 'audit-unverified' || data.kind === 'policy-unavailable') {
          finish(data.kind === 'error' ? 'worker-error' : 'declined', data, data.reason ?? data.message);
        } else {
          finish('delivered', data);
        }
      };
      try {
        worker.postMessage(request);
      } catch (error) {
        finish('worker-error', undefined, String(error));
      }
    });
  }

  function memoryBytes(value) {
    return Number.isSafeInteger(value) && value >= 0;
  }

  function validRuntime(runtime) {
    return Number.isFinite(runtime?.elapsedMs) && runtime.elapsedMs >= 0 &&
      memoryBytes(runtime.allocatorPeakBytes) && memoryBytes(runtime.wasmMemoryBytes);
  }

  function qualifies(snapshot, game, options) {
    const key = value => typeof value === 'string' && /^[a-f0-9]{64}$/.test(value);
    const pot = (game.potBeforeStreet + game.streetBets[0] + game.streetBets[1]) / game.unitsPerBb;
    const quality = snapshot?.quality;
    return key(snapshot?.gameKey) && key(snapshot.strategyKey) &&
      Number.isSafeInteger(snapshot.iterations) && snapshot.iterations > 0 &&
      memoryBytes(snapshot.estimatedPeakBytes) && snapshot.estimatedPeakBytes <= options.memoryBudgetBytes &&
      quality?.qualified === true && quality.startingPotBb === pot && quality.requestedPotFraction === options.targetPotFraction &&
      quality.requestedTargetBb === pot * options.targetPotFraction && Number.isFinite(quality.nashConvBb) &&
      quality.nashConvBb >= 0 && quality.nashConvBb <= quality.requestedTargetBb;
  }

  function validView(view, snapshot, path) {
    return view?.gameKey === snapshot.gameKey && view.strategyKey === snapshot.strategyKey &&
      Array.isArray(view.path) && view.path.length === path.length && view.path.every((id, index) => id === path[index]);
  }

  function viewMetadata(view) {
    return {
      gameKey: view.gameKey, strategyKey: view.strategyKey, path: view.path, state: view.state,
      actions: view.actions, rows: view.rows?.length, chanceCards: view.chanceCards?.length,
    };
  }

  function withoutReply(measurement) {
    const { reply, delivered, ...record } = measurement;
    return record;
  }

  async function navigate(send, snapshot, root, row) {
    if (!root.actions.some(action => action.id === 'check')) return 'missing-check';
    async function read(label, path) {
      const response = await send(label, { kind: 'view', strategyKey: snapshot.strategyKey, path });
      const { reply, status } = response;
      const navigation = { label, path, ...withoutReply(response) };
      row.navigation.push(navigation);
      if (status !== 'delivered') return null;
      if (reply.kind !== 'view' || reply.gameKey !== snapshot.gameKey || !validView(reply.view, snapshot, path)) {
        navigation.status = 'invalid-view';
        return null;
      }
      navigation.status = 'verified';
      navigation.view = viewMetadata(reply.view);
      return reply.view;
    }

    const first = await read('first-check', ['check']);
    if (!first || !await read('repeat-check', ['check'])) return 'navigation-failed';
    if (!first.actions.some(action => action.id === 'check')) return 'missing-second-check';
    const closed = await read('check-check', ['check', 'check']);
    if (!closed) return 'navigation-failed';
    if (closed.state.phase === 'showdown') return 'measured';
    const card = closed.chanceCards[0]?.card;
    if (closed.state.phase !== 'chance' || !Number.isInteger(card)) return 'missing-next-card';
    const dealt = ['check', 'check', `card:${card}`];
    return await read('first-next-street', dealt) && await read('repeat-next-street', dealt) ? 'measured' : 'navigation-failed';
  }

  function samePolicy(snapshot, target) {
    return snapshot.gameKey === target.gameKey && snapshot.strategyKey === target.strategyKey &&
      snapshot.iterations === target.iterations && snapshot.quality.nashConvBb === target.quality.nashConvBb;
  }

  function matchesAudit(audit, snapshot, reference) {
    return audit?.baseGameKey === snapshot.gameKey && audit.baseStrategyKey === snapshot.strategyKey &&
      audit.expandedGameKey === reference.gameKey && audit.expandedStrategyKey === reference.strategyKey &&
      audit.startingPotBb === snapshot.quality.startingPotBb && audit.restrictedNashConvBb === snapshot.quality.nashConvBb &&
      Number.isFinite(audit.expandedNashConvBb) && audit.expandedNashConvBb >= 0;
  }

  function validAdaptiveMetadata(metadata) {
    return Number.isSafeInteger(metadata?.screenedCandidates) && metadata.screenedCandidates >= 0 &&
      Number.isSafeInteger(metadata.legalCandidates) && metadata.legalCandidates >= 0 &&
      metadata.legalCandidates <= metadata.screenedCandidates && typeof metadata.warmStart === 'boolean';
  }

  async function measure({ fixture, workerUrl, limitMs, options, row, setPending, adaptive }) {
    const { game } = fixture;
    const started = performance.now();
    const worker = new Worker(workerUrl);
    let nextRequestId = 1;
    const send = (stage, request) => exchange(worker, {
      schemaVersion: 1, jobId: 1, ...(request.kind === 'start' ? {} : { requestId: nextRequestId++ }), ...request,
    }, limitMs, setPending(stage), request.kind === 'start' ? started : performance.now());
    try {
      const solved = await send('baseline', { kind: 'start', game, options });
      row.baseline = withoutReply(solved);
      if (solved.status !== 'delivered') return solved.status;
      const { snapshot: base, view: baseView, runtime: baseRuntime } = solved.reply;
      Object.assign(row.baseline, { snapshot: base, runtime: baseRuntime });
      if (solved.reply.kind !== 'complete' || !qualifies(base, game, options) || solved.reply.gameKey !== base.gameKey ||
        !validView(baseView, base, []) || !validRuntime(baseRuntime)) return 'invalid-baseline';
      row.baseline.view = viewMetadata(baseView);

      const activeKeys = { gameKey: base.gameKey, strategyKey: base.strategyKey };
      const audited = await send('audit', { kind: 'audit', ...activeKeys, ...(adaptive ? { adaptive: true } : {}) });
      row.audit = withoutReply(audited);
      if (audited.reply?.adaptive !== undefined) row.audit.adaptive = audited.reply.adaptive;
      if (audited.status !== 'delivered') return audited.status;
      const { expandedSnapshot: reference, audit: original, retainedPolicy, riverTrials, runtime, combinedEstimatedPeakBytes } = audited.reply;
      Object.assign(row.audit, { reference, score: original, retainedPolicy, riverTrials, runtime, combinedEstimatedPeakBytes });
      if (audited.reply.kind !== 'audit' || audited.reply.gameKey !== base.gameKey || audited.reply.strategyKey !== base.strategyKey ||
        !qualifies(reference, game, options) || reference.gameKey === base.gameKey || !matchesAudit(original, base, reference) ||
        (adaptive && !validAdaptiveMetadata(row.audit.adaptive)) || !validRuntime(runtime) || !memoryBytes(combinedEstimatedPeakBytes) ||
        combinedEstimatedPeakBytes < reference.estimatedPeakBytes || combinedEstimatedPeakBytes > options.memoryBudgetBytes) {
        return 'invalid-audit';
      }
      if (!retainedPolicy) return 'no-retained-policy';
      const { additions, snapshot: target, audit: checked } = retainedPolicy;
      if (!qualifies(target, game, options) || target.gameKey === base.gameKey || !Array.isArray(additions) || !additions.length) {
        return 'invalid-retained-policy';
      }

      const fullReference = samePolicy(target, reference);
      const promotedAuditGameKey = checked?.expandedGameKey ?? (fullReference ? target.gameKey : null);
      const promotedAuditStrategyKey = checked?.expandedStrategyKey ?? (fullReference ? target.strategyKey : null);
      row.referenceMatch = {
        game: promotedAuditGameKey === original.expandedGameKey,
        strategy: promotedAuditStrategyKey === original.expandedStrategyKey,
      };
      if (!row.referenceMatch.game || !row.referenceMatch.strategy) return 'reference-mismatch';
      if (game.board.length === 3 ? !fullReference : fullReference || !matchesAudit(checked, target, reference)) {
        return 'unexpected-retained-policy';
      }

      const applied = await send('apply', {
        kind: 'activate-policy', ...activeKeys, targetGameKey: target.gameKey, targetStrategyKey: target.strategyKey, path: [],
      });
      row.apply = withoutReply(applied);
      if (applied.status !== 'delivered') return applied.status;
      const { snapshot: promoted, view: promotedView, runtime: applyRuntime } = applied.reply;
      Object.assign(row.apply, { snapshot: promoted, runtime: applyRuntime });
      if (applied.reply.kind !== 'policy-activated' || applied.reply.gameKey !== base.gameKey || applied.reply.strategyKey !== base.strategyKey ||
        !qualifies(promoted, game, options) || !samePolicy(promoted, target) || !validView(promotedView, promoted, []) || !validRuntime(applyRuntime)) {
        return 'invalid-activation';
      }
      row.apply.view = viewMetadata(promotedView);
      row.endToEndMs = applied.delivered - started;
      const after = fullReference ? promoted.quality.nashConvBb : checked.expandedNashConvBb;
      row.quality = {
        startingPotBb: original.startingPotBb, targetPotFraction: options.targetPotFraction,
        originalExpandedNashConvBb: original.expandedNashConvBb, refinedNashConvBb: promoted.quality.nashConvBb,
        refinedExpandedNashConvBb: after, improvementBb: original.expandedNashConvBb - after,
        referenceTargetMet: after <= promoted.quality.requestedTargetBb,
      };
      row.memory = {
        measuredThrough: 'activation',
        projectedCombinedPeakBytes: combinedEstimatedPeakBytes,
        baselineEstimatedPeakBytes: base.estimatedPeakBytes,
        referenceEstimatedPeakBytes: reference.estimatedPeakBytes,
        refinedEstimatedPeakBytes: promoted.estimatedPeakBytes,
        allocatorPeakBytes: Math.max(baseRuntime.allocatorPeakBytes, runtime.allocatorPeakBytes, applyRuntime.allocatorPeakBytes),
        wasmMemoryBytes: Math.max(baseRuntime.wasmMemoryBytes, runtime.wasmMemoryBytes, applyRuntime.wasmMemoryBytes),
      };
      row.navigation = [];
      const navigationStatus = await navigate(send, promoted, promotedView, row);
      return navigationStatus === 'measured' && !row.quality.referenceTargetMet ? 'reference-quality-miss' : navigationStatus;
    } finally {
      worker.terminate();
    }
  }

  globalThis.postflopRefinementBenchmark = async function ({
    workerUrl, ids = defaultFixtureIds, repeats = 1, limitMs = 60_000, cacheState = 'unspecified',
    memoryBudgetBytes = defaultMemoryBudgetBytes, adaptive = false,
  }) {
    if (globalThis.postflopRefinementReport?.complete === false) throw new Error('A refinement benchmark is already running');
    if (!workerUrl || !ids.length || ids.some(id => !fixtureIds.includes(id)) ||
      !Number.isSafeInteger(repeats) || repeats < 1 || !Number.isFinite(limitMs) || limitMs <= 0 || typeof adaptive !== 'boolean') {
      throw new Error('Invalid refinement benchmark schedule');
    }
    if (!memoryBytes(memoryBudgetBytes) || memoryBudgetBytes < 16_777_216 || memoryBudgetBytes > 4_000_000_000) {
      throw new Error('Invalid refinement benchmark memory budget');
    }
    const options = { targetPotFraction: 0.005, memoryBudgetBytes };
    const available = [...globalThis.postflopExpansionFixtures(), ...(globalThis.postflopRefinementWideFlops ?? [])];
    const fixtures = ids.map(id => available.find(fixture => fixture.id === id));
    if (fixtures.some(fixture => !fixture)) throw new Error('Evaluate expansion-browser-source.mjs output before the refinement benchmark');
    const report = globalThis.postflopRefinementReport = {
      schema: 'postflop-refinement-browser-worker-v1',
      measurement: 'fresh worker creation through verified activation delivery, with separate navigation round trips',
      cacheState, userAgent: navigator.userAgent, hardwareConcurrency: navigator.hardwareConcurrency,
      crossOriginIsolated, workerUrl, options, fixtures, repeats, limitMs, results: [], pending: null, active: null, complete: false,
      ...(adaptive ? { adaptive: true } : {}),
    };
    try {
      for (let trial = 0; trial < repeats; trial++) {
        const order = trial % 2 ? [...fixtures].reverse() : fixtures;
        for (const fixture of order) {
          const row = { id: fixture.id, trial, foregroundThroughout: document.visibilityState === 'visible' };
          report.active = row;
          const onVisibility = () => { if (document.visibilityState !== 'visible') row.foregroundThroughout = false; };
          const setPending = stage => {
            report.pending = { id: fixture.id, trial, stage, last: null };
            return report.pending;
          };
          document.addEventListener('visibilitychange', onVisibility);
          try {
            row.status = await measure({ fixture, workerUrl, limitMs, options, row, setPending, adaptive });
          } catch (error) {
            row.status = 'benchmark-error';
            row.reason = String(error);
          } finally {
            document.removeEventListener('visibilitychange', onVisibility);
          }
          report.results.push(row);
          report.active = null;
        }
      }
    } finally {
      report.complete = true;
      report.active = null;
      report.pending = null;
    }
    return { complete: true, results: report.results.length };
  };
})();
