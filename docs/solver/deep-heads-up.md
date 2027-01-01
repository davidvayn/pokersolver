# Weighted heads-up studies

## Starting a study

- **Preflop → Heads-up cash** shows 100 and 200 BB charts for each of six decisions. A practice link preselects the depth and line.
- **Solver → Postflop study → From preflop** places the editable flop beside the depth, pot type, hero seat, support limit and opponent model. Board changes and opponent reads update the two range previews. **Solve flop** runs the study. **Solve and play** deals from that result. **Load ranges** allows edits to the generated game first.
- **Practice → Live solver → Deep heads-up flop setup** uses the same builder. Choose **Load deep flop**, then solve the spot. Editing the imported ranges, stacks, pot or board switches to a custom game.
- In Solver, the pre-solve grids show each seat's input weights after board blockers. The fill within each class is the average across its unblocked combos. After solving, the matrix shows the acting seat's strategy. Expand **NashConv** for the model assumptions, ranges and worker timings.

The starting pot and stacks reflect matched commitments. The deep preset offers a 33% bet on the flop, 50% on the turn and 75% on the river for both seats, plus legal opening all-ins and zero raises. Standard requires NashConv at most 0.5% of the starting pot. A tighter existing target is kept. The minimum working budget is 1 GiB for 32 or 64 combos and 2 GiB for larger limits or full support. The worker checks the actual game before solving. Some larger games and replays still exceed their budgets.

### What the numbers cover

The [offline generator](../../scripts/preflop-deep/README.md) trains a rake-free heads-up game with 0.5/1 BB blinds. The button opens to 2.5 BB or folds. Further raises go to 10, 25, 60 BB and all-in. Each chart uses 169 classes with exact compatible private-deal counts. Non-all-in calls use a frozen river continuation, with no flop or turn wagers during preflop training. A separate postflop solve starts on the selected flop.

| Starting stacks | Training NashConv in BB/hand | Holdout NashConv in BB/hand |
| --- | ---: | ---: |
| 100 BB | 0.00003168 | 0.00062679 |
| 200 BB | 0.00002718 | 0.00095037 |

Both values measure **preflop deviations under that continuation model**. Each depth uses 1,600 DCFR iterations, 32,768 training boards and 32,768 independently seeded holdout boards. At export, action probabilities below 0.001% go to zero and each row is normalized. The holdout gap includes sampling error. Full-game equilibrium and exploitability remain unmeasured. The app's existing full-hand engine and accepted studies remain separate.

The builder multiplies each seat's own action frequencies along the line. It removes board conflicts before sampling. Full support keeps every positive-weight unblocked combo. Smaller supports stratify by made hand, strength, draws and blockers, sample without replacement with a seeded probability-proportional design and reweight the selected combos to represent their groups. The two seats use separate deterministic random streams. Pinning a supported exact hero combo reserves a place in the sample. A blocked or zero-reach hand fails explicitly. The coverage figures describe the original mass of the selected combos before sample reweighting.

NashConv is the sum of both seats' best-response gains in the **loaded** postflop game. It does not cover the error from sampling, the omitted bet sizes or an incorrect opponent model. Use different seeds or full support to check sampling sensitivity. Use an expanded-tree audit to assess extra sizes.

## Opponent reads

The default **Weighted baseline** adds no exploration probability. A read changes only the opponent's last preflop action leading to the selected pot. Hero's preflop range and the earlier reach factors stay fixed. Re-solving computes both players' postflop strategies against the new ranges. The model makes no assumptions about future bluffs, folds or calls.

| Pot | BB opponent | Button opponent |
| --- | --- | --- |
| Single-raised | Calls the open | Opens |
| 3-bet | 3-bets the open | Calls the 3-bet |
| 4-bet | Calls the 4-bet | 4-bets |
| 5-bet | 5-bets | Calls the 5-bet |

**Observed counts** and **Import opponent history** use only matching opportunities at the specified depth and decision. With at least 50 opportunities the one-sided 95% Wilson lower bound must exceed baseline by at least 3 percentage points. The target is the lower bound, capped at 10 points above baseline. These conservative thresholds are engineering choices. They cannot identify the actual hands an opponent added.

**Loose-aggressive (LAG)** assumes 10 points more raises or 5 points more calls. **Loose-passive** assumes 10 points more calls or 5 points more opens and leaves re-raises unchanged. These are explicit scenarios. Choosing a preset discards observed counts from the editor. No profile changes another profile or the bundled policies.

For either source, rank reachable hand classes by increasing loss from taking that action under the frozen baseline. Increase their frequencies up to 100% in that order, stopping at the target using compatible deal mass. Only the final additional class may need a partial increase. This ranking is a model of marginal hands, not a best-response guarantee. The rate is measured before flop blockers.

### Local hand import

Use one JSON array per opponent, up to 8 MiB. Each public row describes all preflop actions from a completed hand. Seat 0 is BB and seat 1 is BTN. A raise amount is the total commitment in big blinds. When supplied, opponent IDs must match across every row.

```json
[
  {
    "opponentId": "villain-a",
    "handId": "1",
    "depth": 200,
    "opponentSeat": 0,
    "actions": [
      { "seat": 1, "kind": "raise", "raiseToBb": 2.5 },
      { "seat": 0, "kind": "raise", "raiseToBb": 7.5 },
      { "seat": 1, "kind": "fold" }
    ]
  }
]
```

A completed Slumbot log can instead provide `no`, `action` and `client_pos` for each hand. This adapter assumes 200 BB and 100 chips per BB. The import worker processes the betting history locally and returns aggregate counters only. Each import replaces the previous file. Records with duplicate hand IDs count once. No private cards, outcomes, tokens or session login are required. Leaving the editor discards the imported file's counters except for the selected read on the loaded study. A future match adapter can call `OpponentObservations.recordCompletedHand` after settlement and query `evidence` before the next deal.

In the example, BB's 7.5 BB raise counts toward the 3-bet rate facing a 2.5 BB open. The subsequent fold faces a different price from the modeled 10 BB, so it contributes nothing to that decision. A limp counts as an opportunity to open and also ends the matching prefix.

An offline check of 47 previously completed hands gave 23 opens in 24 opportunities. Facing a 2.5 BB open, BB called 8 times and raised 7 times in 19 opportunities. None of these decisions met the evidence threshold. No new match was played.

## Checking a decision

Choose a reached combo in Solver or a played decision in Live Review and run **Check decision convergence**. A separate worker recreates the selected game, training schedule and frozen strategy identity, then checks two later qualified policies. The report compares action EVs and frequencies by action ID at the exact board, path, actor and combo. It does not replace the played strategy.

- Drift above 0.10 BB for an action EV, above 5 percentage points in an action frequency, or more than 0.10 BB between the best single action and the current mix flags a local issue. This last comparison holds subsequent play fixed.
- A chance-adjusted public path below 0.01%, zero reach, missing combo or missing EV prevents a reassuring verdict. Three qualified checkpoints are needed to report stability.
- A replay must fit beside the active worker and its view allowance. A 30-second deadline, 4,096-update ceiling, missing warm-start provenance or changed strategy can make the check unavailable. Cancelling a replay leaves the study intact.

## Browser WASM measurements

A local production build ran in one visible, cross-origin-isolated tab in headless Chrome on an Apple M5 with 16 GiB. The production worker reported ten compute lanes. The benchmark used Ac Jd 7h, seed 1 and the compact preset. It ran three serial passes in the same order, each with a new range worker, a new solver worker, then a replay worker while the frozen solver remained allocated. Repeats measure timing variability on the same inputs.

The solve column includes worker initialization, training, qualification and delivery of the first root view. The check column measures a separate optional replay for the highest-posterior-weight OOP combo at the root. Total includes range setup and both worker operations. All times are medians of elapsed seconds through the worker reply, excluding UI rendering. The gap is the largest initial NashConv as a percentage of the configured starting pot. The last column counts replays that met all three decision tolerances.

| BB | Pot | Opponent read | OOP / IP combos | Solve s | Check s | Total s | Gap | Stable |
| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 100 | Single-raised | Baseline | 32 / 32 | 1.93 | 2.66 | 4.61 | 0.217% | 3/3 |
| 200 | Single-raised | Baseline | 32 / 32 | 2.01 | 2.83 | 4.85 | 0.280% | 3/3 |
| 100 | Single-raised | Baseline | 64 / 64 | 2.30 | 3.49 | 5.82 | 0.299% | 3/3 |
| 200 | Single-raised | Baseline | 64 / 64 | 2.35 | 3.57 | 5.95 | 0.479% | 3/3 |
| 100 | Single-raised | Baseline | 128 / 128 | 4.81 | 7.44 | 12.27 | 0.463% | 3/3 |
| 200 | Single-raised | Baseline | 128 / 128 | 4.99 | 7.47 | 12.48 | 0.349% | 3/3 |
| 100 | 3-bet | Baseline | 64 / 64 | 3.56 | 4.76 | 8.33 | 0.418% | 3/3 |
| 200 | 3-bet | Baseline | 64 / 64 | 5.34 | 7.33 | 12.67 | 0.330% | 3/3 |
| 100 | 5-bet | Baseline | 42 / 109 | 0.76 | 1.19 | 1.96 | 0.356% | 3/3 |
| 200 | 5-bet | Baseline | 48 / 100 | 3.34 | 4.72 | 8.08 | 0.309% | 0/3 |
| 200 | 3-bet | LAG | 64 / 64 | 6.20 | 8.20 | 14.42 | 0.337% | 0/3 |
| 200 | 3-bet | 80/200 raises | 64 / 64 | 6.59 | 8.45 | 15.05 | 0.337% | 0/3 |
| 200 | 3-bet | 7/19 raises | 64 / 64 | 5.48 | 7.14 | 12.74 | 0.330% | 3/3 |
| 100 | Single-raised | Loose-passive | 64 / 64 | 2.32 | 3.58 | 5.91 | 0.474% | 3/3 |

All 42 solves met the configured 0.5% target. The longest solve took 6.96 s. Optional verification pushed several totals past 10 s. The full-support cases cover the two narrow five-bet ranges only. A single board and seed cannot establish performance or stability on arbitrary ranges.

The 7/19 case reproduced the unadjusted 200 BB three-bet game and strategy. The illustrative 80/200 count and LAG preset both raised the model's 17.62% BB three-bet rate to 27.62%, yielding the same wider game and the same frozen strategy. Hero's input range was unchanged. The profile EV across different games cannot establish winnings against a real opponent.

The checks flagged 9 of 42 decisions. The 200 BB five-bet spot showed 0.244 BB maximum action EV drift. The wider 200 BB three-bet spot showed 9.79 percentage points of frequency drift under both equivalent inputs. Since the repetitions reused the same strategies, these nine flags represent two distinct game/decision pairs. They do not estimate how often arbitrary decisions will be unstable.

A separate heads-up river regression uses the original study inputs for K♥7♥ on 8♠8♦5♦T♣A♥ facing the modeled bet. The original strategy passed the global check at 0.410% NashConv. At 200, 232 and 264 updates, calling had EV −0.415, −0.139 and +0.254 BB respectively. Its initial frequency was 46.4% and the maximum single-action gain over the mix was 0.214 BB. This decision remains outside tolerance. The test checks the sign change and diagnostic behavior without playing an external hand.

### Reproduction

1. Build the production application with `npm run build` and serve it locally with `npm start`.
2. Run `node scripts/postflop/deep-benchmark-input.mjs` to generate the benchmark command for that build. The script gets the setups and river input from the [browser measurements](../../data/postflop/deep-studies-2026-12-31.json.gz). It reads the worker URLs from the local build.
3. Run that command on the production origin in an isolated, foreground Chrome tab with cross-origin isolation and no concurrent benchmark or build. The [runner](../../scripts/postflop/deep-benchmark.js) records its result in `globalThis.deepReport`. Wait for `pending` to become false and check every row for errors.
4. `npx vitest run lib/postflop/deep-benchmark.test.ts` checks the committed receipt against the builder, replay budget, game and policy identities, snapshots, views and decision tolerances.
