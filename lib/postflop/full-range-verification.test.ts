import { readFileSync } from 'node:fs';
import { beforeAll, describe, expect, it } from 'vitest';
import { comboKey, parseCard } from '@/lib/cards';
import { buildDeepSetup, type DeepSetupInput } from './deep-setup';
import { verifyFullRangeQualification, verifyFullRangeSetup } from './full-range-verification';
import { LiveRanges } from './live-ranges';
import * as wasm from './pkg/postflop_core.js';
import { testOptions, testSnapshot, testView } from './test-support';
import type { CoreReply, PostflopGameSpec, RiverSnapshot } from './types';

const input: DeepSetupInput = { depth: 100, line: 'single', board: 'Ac Jd 7h' };
const lines = [
  { line: 'single', pot: 5, hero: { seat: 1, cards: 'As Kh' } },
  { line: 'threeBet', pot: 20, hero: { seat: 0, cards: 'As Kh' } },
  { line: 'fourBet', pot: 50, hero: { seat: 1, cards: 'As Kh' } },
  { line: 'fiveBet', pot: 120, hero: { seat: 0, cards: 'As Ks' } },
] as const;

describe.each([100, 200] as const)('%i BB full weighted chart inputs', depth => {
  it.each(lines)('preserves both seat reaches in the $line pot, including with an exact hero and read', ({ line, pot, hero }) => {
    const setup = { ...input, depth, line };
    const baseline = buildDeepSetup(setup);
    const evidence = verifyFullRangeSetup(setup, baseline);
    expect(baseline.metadata.potBb).toBe(pot);
    expect(baseline.metadata.stackBb).toBe(depth - pot / 2);
    // A complete range can itself be narrow after five bets.
    if (depth === 100 && line === 'fiveBet') expect(evidence.comboCounts).toEqual([130, 18]);
    else expect(evidence.comboCounts.every(count => count > 32)).toBe(true);
    expect(evidence.compatibleMass).toBeGreaterThan(0);

    const pinned = { ...setup, hero };
    const exact = buildDeepSetup(pinned);
    expect(exact.game).toEqual(baseline.game);
    expect(exact.hero).toEqual({ seat: hero.seat, comboKey: comboKey(parseCard('As'), parseCard(hero.cards.slice(3))) });
    expect(verifyFullRangeSetup(pinned, exact)).toEqual(evidence);

    const withRead: DeepSetupInput = { ...pinned, opponent: { seat: hero.seat === 0 ? 1 : 0, evidence: { profile: 'lag' } } };
    const adjusted = buildDeepSetup(withRead);
    expect(adjusted.game.ranges[hero.seat]).toEqual(baseline.game.ranges[hero.seat]);
    expect(adjusted.game.ranges[withRead.opponent!.seat]).not.toEqual(baseline.game.ranges[withRead.opponent!.seat]);
    verifyFullRangeSetup(withRead, adjusted);

    const raiserRead: DeepSetupInput = { ...setup, opponent: { seat: hero.seat, evidence: { profile: 'lag' } } };
    const adjustedRaiser = buildDeepSetup(raiserRead);
    expect(adjustedRaiser.game.ranges[1 - hero.seat]).toEqual(baseline.game.ranges[1 - hero.seat]);
    verifyFullRangeSetup(raiserRead, adjustedRaiser);
  });
});

describe('full-range setup evidence against incomplete or altered returns', () => {
  it('checks insufficient and sufficient observed counts against the original action', () => {
    const setup = { ...input, depth: 200, line: 'threeBet' } as const;
    const observation = { depth: 200, decision: 'vsOpen', action: 'raise' } as const;
    const sparse: DeepSetupInput = { ...setup, opponent: { seat: 0, evidence: { ...observation, taken: 7, opportunities: 19 } } };
    const supported: DeepSetupInput = { ...setup, opponent: { seat: 0, evidence: { ...observation, taken: 42, opportunities: 150 } } };
    const baseline = buildDeepSetup(setup);
    const sparseResult = buildDeepSetup(sparse);
    const widerResult = buildDeepSetup(supported);
    expect(sparseResult.game).toEqual(baseline.game);
    expect(widerResult.metadata.adjustment?.status).toBe('wider');
    expect(widerResult.game.ranges[0]).not.toEqual(baseline.game.ranges[0]);
    verifyFullRangeSetup(sparse, sparseResult);
    verifyFullRangeSetup(supported, widerResult);
    expect(() => verifyFullRangeSetup(supported, sparseResult)).toThrow(/opponent read/);
    expect(() => verifyFullRangeSetup(supported, { ...widerResult, game: baseline.game })).toThrow(/combo/);
  });

  it('rejects a reweighted sample with matching claimed support', () => {
    const result = buildDeepSetup(input);
    expect(() => verifyFullRangeSetup({ ...input, support: 'full', seed: 1 } as DeepSetupInput, result)).toThrow(/legacy sampled setup/);
    const sampled = result.game.ranges.map(range => range.slice(0, 32).map(row => ({ ...row, weight: 1 }))) as PostflopGameSpec['ranges'];
    result.game.ranges = sampled;
    result.metadata.usedCombos = [32, 32];
    result.metadata.availableCombos = [32, 32];
    expect(() => verifyFullRangeSetup(input, result)).toThrow(/reported support/);
  });

  it.each([0, 1] as const)('rejects the same combo count with altered seat %i weights or identities', seat => {
    const result = buildDeepSetup(input);
    const altered = structuredClone(result);
    const row = altered.game.ranges[seat][0];
    row.weight /= 2;
    expect(() => verifyFullRangeSetup(input, altered)).toThrow(/weight/);
    row.comboKey = result.game.ranges[seat][1].comboKey;
    expect(() => verifyFullRangeSetup(input, altered)).toThrow(/duplicate combo/);
    row.comboKey = comboKey(parseCard('Ac'), parseCard('As'));
    expect(() => verifyFullRangeSetup(input, altered)).toThrow(/weight/);
  });

  it('rejects an exact-combo result used for the wrong hero or altered betting geometry', () => {
    const pinned = { ...input, hero: { seat: 1, cards: 'As Kh' } } as const;
    const result = buildDeepSetup(pinned);
    expect(() => verifyFullRangeSetup({ ...pinned, hero: { seat: 1, cards: 'As Ks' } }, result)).toThrow(/exact hero/);
    result.game.betting.streets[0].bets[0] = [{ kind: 'pot', basisPoints: 3500 }];
    expect(() => verifyFullRangeSetup(pinned, result)).toThrow(/betting grid/);
  });
});

describe('full-range qualification receipt checks', () => {
  beforeAll(() => wasm.initSync({ module: readFileSync('lib/postflop/pkg/postflop_core_bg.wasm') }));

  function inspect(game: PostflopGameSpec) {
    const reply = JSON.parse(wasm.postflop_request(JSON.stringify({ schemaVersion: 1, op: 'inspect', game }))) as CoreReply;
    if (!reply.ok) throw new Error(reply.error.message);
    return reply.result;
  }

  function receipt(nashConvBb?: number) {
    const setup = { ...input, line: 'fiveBet' } as const;
    const result = buildDeepSetup(setup);
    const { game } = result;
    const inspection = inspect(game);
    const options = { ...testOptions };
    const potBb = result.metadata.potBb;
    const target = potBb * options.targetPotFraction;
    const gap = nashConvBb ?? target;
    // Synthetic quality data to exercise the verifier's threshold and identity
    // checks. Core game identity and canonicalized ranges come from real WASM.
    const snapshot: RiverSnapshot = {
      ...testSnapshot(game), gameKey: inspection.gameKey,
      quality: { ...testSnapshot(game).quality, profileValueBb: [0, potBb], bestResponseValueBb: [gap, potBb],
        responseGainBb: [gap, 0], nashConvBb: gap, exploitabilityBb: gap / 2, attainedPotFraction: gap / potBb },
    };
    const view = {
      ...testView(game), gameKey: snapshot.gameKey, state: inspection.state, actions: inspection.actions,
      rows: new LiveRanges(game).publicRanges()[0].map(({ comboKey, weight }) => ({
        comboKey, posteriorWeight: weight, probabilities: inspection.actions.map((_, index) => index === 0 ? 1 : 0),
        actionEvBb: inspection.actions.map(() => 0), policyEvBb: 0,
      })),
    };
    return { setup, result, options, snapshot, inspection, view };
  }

  it('accepts an exact 0.5% gap with matching full priors and joint posterior', () => {
    const { setup, result, options, snapshot, inspection, view } = receipt();
    expect(verifyFullRangeQualification(setup, result, options, snapshot, inspection, view).comboCounts)
      .toEqual(result.metadata.availableCombos);
  });

  it('rejects a threshold rounded to 0.5%, even when the true overage is below protocol display tolerances', () => {
    const { setup, result, options, snapshot, inspection, view } = receipt(0.6 + Number.EPSILON);
    snapshot.quality.requestedTargetBb = snapshot.quality.nashConvBb;
    expect((100 * snapshot.quality.attainedPotFraction).toFixed(1)).toBe('0.5');
    expect(() => verifyFullRangeQualification(setup, result, options, snapshot, inspection, view)).toThrow(/qualification target/);
  });

  it('rejects a borrowed game key or a silently changed normalized IP weight', () => {
    const { setup, result, options, snapshot, inspection, view } = receipt();
    expect(() => verifyFullRangeQualification(setup, result, options,
      { ...snapshot, gameKey: 'f'.repeat(64) }, inspection, view)).toThrow(/core game identity/);
    inspection.canonicalGame.ranges[1][0].weight /= 2;
    expect(() => verifyFullRangeQualification(setup, result, options, snapshot, inspection, view)).toThrow(/core seat 1/);
  });

  it('rejects an altered root posterior and an excessive probability residual', () => {
    const { setup, result, options, snapshot, inspection, view } = receipt();
    const corrupt = structuredClone(view);
    const delta = corrupt.rows[0].posteriorWeight / 2;
    corrupt.rows[0].posteriorWeight -= delta;
    corrupt.rows[1].posteriorWeight += delta;
    expect(() => verifyFullRangeQualification(setup, result, options, snapshot, inspection, corrupt)).toThrow(/root posterior/);
    snapshot.quality.probabilityResidual = 1e-5;
    expect(() => verifyFullRangeQualification(setup, result, options, snapshot, inspection, view)).toThrow(/numerical residuals/);
  });

  it('rejects a claimed pass with actual best-response gains above the target', () => {
    const { setup, result, options, snapshot, inspection, view } = receipt();
    snapshot.quality.bestResponseValueBb[0] += Number.EPSILON;
    expect(() => verifyFullRangeQualification(setup, result, options, snapshot, inspection, view)).toThrow(/qualification target/);
  });
});
