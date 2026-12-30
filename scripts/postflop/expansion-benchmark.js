// Load through Runtime.evaluate in an isolated, foreground Chrome tab on /solver.
// Pass the emitted app worker URL and the production expansion helpers.
(() => {
  const unitsPerBb = 1000;

  function cardId(card) {
    return 4 * '23456789TJQKA'.indexOf(card[0]) + 'cdhs'.indexOf(card[1]);
  }

  function combo(a, b, weight) {
    const high = Math.max(a, b);
    return { comboKey: high * (high - 1) / 2 + Math.min(a, b), weight };
  }

  function exact(holdings) {
    return holdings.map(([cards, weight]) => combo(cardId(cards.slice(0, 2)), cardId(cards.slice(2)), weight));
  }

  function broadRiverRange(board, seat) {
    const rows = [];
    for (let high = 1; high < 52; high++) {
      if (board.includes(high)) continue;
      for (let low = 0; low < high; low++) {
        if (board.includes(low)) continue;
        const top = Math.floor(high / 4);
        const bottom = Math.floor(low / 4);
        const suited = high % 4 === low % 4;
        let weight = 0;
        if (top === bottom) weight = seat === 0 ? 0.85 : 1;
        else if (bottom >= 8) weight = seat === 0 ? 1 : 0.75;
        else if (top === 12) weight = suited ? 0.95 : seat === 0 ? 0.45 : 0.7;
        else if (suited && (top >= 9 || top - bottom <= 3)) weight = seat === 0 ? 0.6 : 0.8;
        else if (seat === 1 && top >= 10 && bottom >= 6) weight = 0.35;
        if (weight) rows.push(combo(high, low, weight));
      }
    }
    return rows;
  }

  function study({ board, stackBb, ranges, compactLaterStreets = false, includeAllIn = true }) {
    return {
      schemaVersion: 1,
      unitsPerBb,
      board,
      ranges,
      potBeforeStreet: 20 * unitsPerBb,
      stacks: [stackBb * unitsPerBb, stackBb * unitsPerBb],
      streetBets: [0, 0],
      toAct: 0,
      acted: [false, false],
      lastFullRaise: unitsPerBb,
      raises: 0,
      betting: {
        minBet: unitsPerBb,
        maxRaises: 1,
        includeAllIn,
        streets: Array.from({ length: 3 }, (_, street) => ({
          bets: [0, 1].map(() => street >= board.length - 3 && (!compactLaterStreets || street === 0)
            ? [{ kind: 'pot', basisPoints: 7500 }] : []),
          raises: [[], []],
        })),
      },
      payoff: { kind: 'rake-free' },
    };
  }

  globalThis.postflopExpansionFixtures = function () {
    const flop = study({
      board: ['Jh', '8d', '4h'].map(cardId), stackBb: 35, compactLaterStreets: true,
      ranges: [
        exact([['JsJd', 1], ['AsJc', 0.65], ['AhQh', 0.85], ['9s8s', 0.5], ['Tc9c', 0.75], ['6h5h', 0.3], ['QsJc', 0.6], ['7s7d', 0.45]]),
        exact([['JdJc', 0.9], ['AdJs', 0.7], ['AhKh', 1], ['Th9h', 0.8], ['8c7c', 0.55], ['AcQc', 0.65], ['TsTd', 0.5], ['Qh9h', 0.35]]),
      ],
    });
    const turn = study({
      board: ['Ks', '9h', '6h', '2c'].map(cardId), stackBb: 50,
      ranges: [
        exact([['Kd9d', 1], ['KhQh', 0.9], ['Qc9c', 0.55], ['JhTh', 0.8], ['7s5s', 0.45], ['8d7d', 0.7]]),
        exact([['KcKd', 0.75], ['9d9s', 1], ['AsKh', 0.85], ['Ah4h', 0.55], ['Ts8s', 0.65], ['Ac5c', 0.35]]),
      ],
    });
    const riverBoard = ['As', '8d', '6h', '4c', '2d'].map(cardId);
    const river = study({
      board: riverBoard, stackBb: 85, ranges: [broadRiverRange(riverBoard, 0), broadRiverRange(riverBoard, 1)],
    });
    // Every ace pair makes a wheel, every QJ loses to KK, and the classes do not
    // block each other. A deliberately restricted game tests omitted overbets.
    const polarized = study({
      board: ['2c', '3d', '4h', '5s', '8c'].map(cardId), stackBb: 50, includeAllIn: false,
      ranges: [
        exact([['AcAd', 1], ['AhAs', 1], ['QcJc', 1], ['QhJs', 1]]),
        exact([['KcKd', 1], ['KhKs', 1]]),
      ],
    });
    // A 5bb bet into 20bb leaves room for both a half-pot and a pot raise.
    // With no configured raise or shove, the original player can only fold or call.
    const facing = {
      ...polarized, stacks: [50_000, 45_000], streetBets: [0, 5_000],
      lastFullRaise: 5_000, acted: [false, true],
    };
    const short = study({
      board: riverBoard, stackBb: 0.8, ranges: [
        exact([['AdAh', 0.6], ['AcKd', 1], ['7h5h', 0.4], ['QhJh', 0.3]]),
        exact([['8c8s', 1], ['AcJd', 0.8], ['9c9s', 0.5], ['7d5d', 0.25]]),
      ],
    });
    return [
      { id: 'flop-connected', game: flop },
      ...(globalThis.postflopExpansionDeepFlop ? [{ id: 'flop-100bb-32', game: globalThis.postflopExpansionDeepFlop }] : []),
      { id: 'turn-two-tone', game: turn },
      { id: 'river-broad', game: river },
      { id: 'river-polarized', game: polarized },
      { id: 'river-facing-bet', game: facing },
      { id: 'river-stack-capped', game: short, expectedDecline: 'every additional size aliases the shove' },
      { id: 'flop-memory-refusal', game: flop, memoryBudgetBytes: 128 * 1024 * 1024,
        expectedDecline: 'expanded audit working memory exceeds its budget' },
    ];
  };

  function exchange(worker, request, limitMs, started, update) {
    return new Promise(resolve => {
      const audit = request.kind === 'audit';
      const progressKind = audit ? 'audit-progress' : 'progress';
      const successKind = audit ? 'audit' : 'complete';
      let last = null;
      const finish = detail => {
        clearTimeout(timer);
        worker.onmessage = worker.onerror = worker.onmessageerror = null;
        resolve({ ...detail, elapsedMs: performance.now() - started });
      };
      const timer = setTimeout(() => finish({ status: 'measurement-limit', last }), limitMs);
      worker.onerror = event => finish({ status: 'worker-error', reason: event.message, last });
      worker.onmessageerror = () => finish({ status: 'worker-error', reason: 'Worker message could not be decoded', last });
      worker.onmessage = ({ data: message }) => {
        if (message?.schemaVersion !== 1 || message.jobId !== request.jobId ||
          (audit && (message.requestId !== request.requestId || message.gameKey !== request.gameKey ||
            message.strategyKey !== request.strategyKey))) {
          finish({ status: 'invalid-identity', message, last });
          return;
        }
        if (message.kind === progressKind) {
          const check = audit ? message.checkpoint : message.snapshot;
          last = {
            gameKey: audit ? message.expandedGameKey : message.gameKey,
            iterations: message.iterations,
            checkedAt: check?.iterations ?? last?.checkedAt,
            quality: check?.quality ?? last?.quality,
            runtime: message.runtime,
          };
          update(last);
        } else if (message.kind === successKind) {
          finish({ status: 'qualified', message, last });
        } else if (message.kind === 'audit-unverified') {
          finish({ status: 'declined', reason: message.reason, last });
        } else if (message.kind === 'error') {
          finish({ status: /memory-budget|tree-limit/.test(message.message) ? 'refused' : 'worker-error',
            reason: message.message, last });
        } else {
          finish({ status: 'invalid-message', message, last });
        }
      };
      try {
        worker.postMessage(request);
      } catch (error) {
        finish({ status: 'worker-error', reason: String(error), last });
      }
    });
  }

  function qualified(snapshot, options) {
    return snapshot?.quality?.qualified && snapshot.quality.requestedPotFraction === options.targetPotFraction &&
      snapshot.quality.nashConvBb <= snapshot.quality.requestedTargetBb &&
      snapshot.estimatedPeakBytes <= options.memoryBudgetBytes;
  }

  async function solve(worker, game, options, limitMs, started, update) {
    const { message, ...result } = await exchange(worker, {
      schemaVersion: 1, kind: 'start', jobId: 1, game, options,
    }, limitMs, started, update);
    if (result.status !== 'qualified') return message ? { ...result, message } : result;
    const { snapshot, view, runtime, gameKey } = message;
    const detail = { ...result, snapshot, runtime, rootActions: view?.actions };
    if (!qualified(snapshot, options) || snapshot.gameKey !== gameKey || view?.gameKey !== gameKey ||
      view.strategyKey !== snapshot.strategyKey) return { ...detail, status: 'invalid-result' };
    return detail;
  }

  function matchesAudit(score, snapshot, reference) {
    return reference && score?.baseGameKey === snapshot.gameKey && score.baseStrategyKey === snapshot.strategyKey &&
      score.expandedGameKey === reference.gameKey && score.expandedStrategyKey === reference.strategyKey &&
      score.expandedGameKey !== snapshot.gameKey && score.startingPotBb === snapshot.quality.startingPotBb &&
      Number.isFinite(score.expandedNashConvBb) && Number.isFinite(score.restrictedNashConvBb);
  }

  async function audit(worker, snapshot, game, options, limitMs, update) {
    const { message, ...result } = await exchange(worker, {
      schemaVersion: 1, kind: 'audit', jobId: 1, requestId: 1,
      gameKey: snapshot.gameKey, strategyKey: snapshot.strategyKey,
    }, limitMs, performance.now(), update);
    if (result.status !== 'qualified') return message ? { ...result, message } : result;
    const { expandedSnapshot, audit: score, runtime, combinedEstimatedPeakBytes, riverTrials } = message;
    const detail = { ...result, expandedSnapshot, score, runtime, combinedEstimatedPeakBytes, riverTrials };
    const validTrials = game.board.length === 5
      ? Array.isArray(riverTrials) && riverTrials.every(trial => qualified(trial?.snapshot, options) &&
        matchesAudit(trial.audit, trial.snapshot, expandedSnapshot) && trial.snapshot.gameKey !== snapshot.gameKey)
      : riverTrials === undefined;
    if (!qualified(expandedSnapshot, options) || !Number.isSafeInteger(combinedEstimatedPeakBytes) ||
      combinedEstimatedPeakBytes < expandedSnapshot.estimatedPeakBytes || combinedEstimatedPeakBytes > options.memoryBudgetBytes ||
      !matchesAudit(score, snapshot, expandedSnapshot) || !validTrials) return { ...detail, status: 'invalid-result' };
    return detail;
  }

  function summarizeAudit(before, after, verified = true) {
    const sameReferenceGame = before.expandedGameKey === after.expandedGameKey;
    const sameReferenceStrategy = before.expandedStrategyKey === after.expandedStrategyKey;
    const comparable = sameReferenceGame && sameReferenceStrategy && verified;
    return {
      sameReferenceGame, sameReferenceStrategy,
      beforeNashConvBb: before.expandedNashConvBb,
      afterNashConvBb: after.expandedNashConvBb,
      improvementBb: comparable ? before.expandedNashConvBb - after.expandedNashConvBb : null,
      improvementPotFraction: comparable ? (before.expandedNashConvBb - after.expandedNashConvBb) / before.startingPotBb : null,
    };
  }

  function sameSize(a, b) {
    return a && a.actor === b.actor && a.kind === b.kind && a.basisPoints === b.basisPoints;
  }

  function verifyReplay(trial, snapshot, audit) {
    const sameGame = trial.snapshot.gameKey === snapshot.gameKey;
    const sameStrategy = trial.snapshot.strategyKey === snapshot.strategyKey;
    const sameReferenceGame = trial.audit.expandedGameKey === audit.expandedGameKey;
    const sameReferenceStrategy = trial.audit.expandedStrategyKey === audit.expandedStrategyKey;
    const sameExpandedNashConv = trial.audit.expandedNashConvBb === audit.expandedNashConvBb;
    const sameRestrictedNashConv = trial.audit.restrictedNashConvBb === audit.restrictedNashConvBb;
    return {
      sameGame, sameStrategy, sameReferenceGame, sameReferenceStrategy, sameExpandedNashConv, sameRestrictedNashConv,
      verified: sameGame && sameStrategy && sameReferenceGame && sameReferenceStrategy && sameExpandedNashConv && sameRestrictedNashConv,
    };
  }

  async function runTrial({ workerUrl, fixture, result, limitMs, helpers, setPending }) {
    const { buildExpandedGame, expansionShortlist, selectExpansion } = helpers;
    const { game } = fixture;
    const { options } = result;
    const { actions, additions } = buildExpandedGame(game);
    result.referenceActions = actions;
    result.referenceAdditions = additions;
    let mark = performance.now();
    let worker = new Worker(workerUrl);
    try {
      result.baseline = await solve(worker, game, options, limitMs, mark, setPending('baseline'));
      if (result.baseline.status !== 'qualified') return result.baseline.status;
      result.baselineAudit = await audit(worker, result.baseline.snapshot, game, options, limitMs, setPending('baseline-audit'));
    } finally {
      worker.terminate();
    }
    if (result.baselineAudit.status !== 'qualified') return result.baselineAudit.status;

    const { score, riverTrials } = result.baselineAudit;
    if (riverTrials) {
      result.riverScreening = expansionShortlist(game, score.candidates).map(opportunity => {
        const trial = riverTrials.find(trial => sameSize(trial.size, opportunity));
        return { opportunity, comparison: trial ? summarizeAudit(score, trial.audit) : null };
      });
    }
    const recommendation = selectExpansion(game, score, riverTrials);
    result.recommendation = recommendation;
    if (!recommendation.size) return 'no-recommendation';
    const screened = riverTrials?.find(trial => sameSize(trial.size, recommendation.size));
    if (riverTrials && !screened) return 'unverified-recommendation';

    const adapted = buildExpandedGame(game, [recommendation.size]).game;
    result.adaptedGame = adapted;
    mark = performance.now();
    worker = new Worker(workerUrl);
    try {
      result.adapted = await solve(worker, adapted, options, limitMs, mark, setPending('adaptive-solve'));
      if (result.adapted.status !== 'qualified') return result.adapted.status;
      if (result.adapted.snapshot.gameKey === result.baseline.snapshot.gameKey) return 'unchanged-adaptation';
      result.adaptedAudit = await audit(worker, result.adapted.snapshot, adapted, options, limitMs, setPending('adaptive-audit'));
    } finally {
      worker.terminate();
    }
    if (result.adaptedAudit.status !== 'qualified') return result.adaptedAudit.status;
    if (screened) result.screenedReplay = verifyReplay(screened, result.adapted.snapshot, result.adaptedAudit.score);
    result.comparison = summarizeAudit(score, result.adaptedAudit.score, result.screenedReplay?.verified);
    if (!result.comparison.sameReferenceGame || !result.comparison.sameReferenceStrategy) return 'reference-mismatch';
    if (result.screenedReplay && !result.screenedReplay.verified) return 'screened-replay-mismatch';
    return 'measured';
  }

  globalThis.postflopExpansionBenchmark = async function ({
    workerUrl, helpers = globalThis.postflopExpansionHelpers, ids, repeats = 1, limitMs = 60000,
    options = {}, fixtures = globalThis.postflopExpansionFixtures(),
  }) {
    if (globalThis.postflopExpansionReport && !globalThis.postflopExpansionReport.complete) {
      throw new Error('An expansion benchmark is already running');
    }
    if (!workerUrl || typeof helpers?.buildExpandedGame !== 'function' || typeof helpers.selectExpansion !== 'function' ||
      typeof helpers.expansionShortlist !== 'function') {
      throw new Error('The emitted worker URL and production expansion helpers are required');
    }
    const selected = ids ? ids.map(id => fixtures.find(fixture => fixture.id === id)) : fixtures;
    if (!selected.length || selected.some(fixture => !fixture) || !Number.isSafeInteger(repeats) || repeats < 1 ||
      !Number.isFinite(limitMs) || limitMs <= 0) throw new Error('Invalid expansion benchmark schedule');
    const report = globalThis.postflopExpansionReport = {
      schema: 'postflop-expansion-browser-worker-v2',
      measurement: 'fresh worker through result delivery for solves, audit request through result delivery for audits including river screening',
      userAgent: navigator.userAgent, hardwareConcurrency: navigator.hardwareConcurrency,
      crossOriginIsolated, workerUrl, limitMs, repeats, fixtures: selected, results: [], active: null, pending: null, complete: false,
    };
    try {
      for (let trial = 0; trial < repeats; trial++) {
        const order = trial % 2 ? [...selected].reverse() : selected;
        for (const fixture of order) {
          const result = {
            id: fixture.id, trial, expectedDecline: fixture.expectedDecline,
            options: { targetPotFraction: 0.005, memoryBudgetBytes: 2_000_000_000, ...options },
            foregroundThroughout: document.visibilityState === 'visible',
          };
          if (fixture.memoryBudgetBytes !== undefined) result.options.memoryBudgetBytes = fixture.memoryBudgetBytes;
          report.active = result;
          const visible = () => {
            if (document.visibilityState !== 'visible') result.foregroundThroughout = false;
          };
          const setPending = stage => {
            report.pending = { id: fixture.id, trial, stage, last: null };
            return last => { report.pending.last = last; };
          };
          document.addEventListener('visibilitychange', visible);
          try {
            result.status = await runTrial({ workerUrl, fixture, result, limitMs, helpers, setPending });
          } catch (error) {
            result.status = 'benchmark-error';
            result.reason = String(error);
          } finally {
            document.removeEventListener('visibilitychange', visible);
          }
          report.results.push(result);
          report.active = null;
        }
      }
    } finally {
      report.complete = true;
      report.pending = null;
      report.active = null;
    }
    return { complete: true, results: report.results.length };
  };
})();
