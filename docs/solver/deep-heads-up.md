# Weighted heads-up studies

## Starting a study

- **Preflop → Heads-up cash** shows 100 and 200 BB charts for each of six decisions. A practice link preselects the depth and line.
- **Solver → Postflop study → From preflop** places the editable flop beside the depth, pot type, hero seat and opponent model. Board changes and opponent reads update the two range previews. **Solve flop** runs the study. **Solve and play** deals from that result. **Load ranges** allows edits to the generated game first.
- **Practice → Live solver → Deep heads-up flop setup** uses the same builder. Choose **Load deep flop**, then solve the spot. Editing the imported ranges, stacks, pot or board switches to a custom game.
- Each preview cell shows the sum of its weights divided by the number of unblocked combos in the class. A thin fill indicates a rare hand. The strategy grid scales the action colors together by the acting player's relative range weight. The split between colors gives the conditional strategy. The inspector gives the actual share of range and the action frequencies.

The starting pot and stacks reflect matched commitments. **Betting menu** changes the available actions while keeping the exact same private hands and weights. Open **Betting tree** to inspect the selected sizes before solving.

### Choosing the betting menu

**Compact** gives each seat a 33% pot opening bet on the flop, 50% on the turn and 75% on the river, plus legal opening all-ins and zero raises. **Adaptive + raises** is the default for new chart setups in both tabs. It keeps those openings, adds a second flop size and allows one raise over a flop bet. Calling a raise can still lead to another street.

The [size selector](../../lib/postflop/adaptive-sizing.ts) screens 29 percentages from 5% to 400% for each seat's bet and raise. It scores gaps between existing bets, the effective stack, the cost of calling and the number of new legal actions. It favors an overbet when stacks allow one. The [expanded game](../../lib/postflop/full-range-expansion.ts) takes one new opening and one regular raise size per seat where legal. A raise percentage applies to the pot **after** calling and is added to the outstanding bet. Targets are rounded to 0.001 BB, capped at the effective stack and deduplicated. A regular raise has to meet the minimum increment.

- In a 5 BB single-raised pot both seats can open for 1.65 BB, 7.5 BB or all-in. Normally, the 50% raise gives a raise to 5.8 BB or 17.5 BB respectively. A shove is also available. Turns and rivers retain the Compact actions, including opening shoves.
- Above 1,810 combined positive-weight combos in single-raised pots, the setup chooses a 33.33% raise to stay within the browser memory plan. That gives a raise to 4.416 BB over 1.65 BB. Over 7.5 BB only the shove is large enough. This choice is made before training.
- In 3-bet, 4-bet and 5-bet pots, a legal shove raise is also available on the turn and river. Regular raises are limited to the flop. For example, at 100 BB in a 5-bet pot, 10% of the 120 BB pot is 12 BB. The 10% raise over it goes to 26.4 BB. The original bettor may then fold or call.

Chart imports set a working budget of 4 GB (4,000,000,000 bytes) for expanded single-raised pots and 2 GiB otherwise. The worker checks the actual game against the budget. A device that cannot allocate the full game may refuse it. It never removes hands or silently changes the requested tree. A second worker for an optional decision check may exceed the combined 4 GB limit even if the study fits on its own.

### What the numbers cover

The [offline generator](../../scripts/preflop-deep/README.md) trains a rake-free heads-up game with 0.5/1 BB blinds. The button opens to 2.5 BB or folds. Further raises go to 10, 25, 60 BB and all-in. Each chart uses 169 hand classes with exact compatible private-deal counts. Non-all-in calls use learned flop, turn and river continuations with hand-strength and draw buckets. An initial fit uses archived chart ranges. The second fit incorporates the updated ranges. Offline exploration belongs only to the training proposal. No extra hands are mixed into the ranges sent to Solver or Practice.

| Starting stacks | New chart, training | New chart, holdout | Old chart, same holdout |
| --- | ---: | ---: | ---: |
| 100 BB | 0.000003362 | 0.003811395 | 0.200262949 |
| 200 BB | 0.000010670 | 0.005572515 | 0.174549633 |

All three columns report preflop NashConv in BB per hand using the new continuation model. The holdout comparison measures fit to that model. It does not establish a win rate against other players.

Each chart uses 2,400 preflop DCFR iterations. For each split the generator uses 32,768 complete public runouts, with no shared runout up to suit permutation, and estimates continuation values for every compatible class pair. Export drops action probabilities below 0.001% and renormalizes each row. The holdout values measure preflop deviations against the same frozen, abstract continuation model. They include sampling error. The full hand, the quality of the continuation itself and alternative bet sizes remain unverified. The pinned native engine and accepted studies retain their existing identities.

The browser multiplies each seat's preflop action frequencies along the line and keeps every unblocked combo with positive reach. It round-trips weights through the editable range fields. A fixed hero hand must already be reachable and compatible with at least one opposing hand. Pinning it leaves the public solve unchanged. The two priors are conditioned on disjoint private cards, and actions and new cards update the posterior reaches.

**Standard** requires the sum of both players' best-response gains (NashConv) to be at most 0.5% of the starting pot. A tighter target is preserved. The browser checks the actual frozen policy over the complete weighted ranges and every legal future card in the configured betting tree. The trainer can quantize regrets and average masses. Both best responses use double precision. A qualified global result can still have unstable EVs for rare actions or hands.

**Expanded-tree NashConv** measures the strategy trained directly with the selected extra actions, including responses to them. The worker needs only one resident game. The number does not measure the cost of playing the Compact strategy against those actions. It also gives no bound on sizes the selector screened out, further raises or unrestricted no-limit play. The separate audit tools can test additional actions when memory permits.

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
- A replay must fit beside the active worker and its view allowance. Small checks have a 30-second deadline. Large flop checks can take up to five minutes. If required, the button asks for up to 4 GB of combined working memory for this replay. A memory refusal, the 4,096-update ceiling, missing warm-start provenance or changed strategy can make the check unavailable. Cancelling a replay leaves the study intact.

## Adaptive full-range browser WASM measurements

See the [selective turn update benchmarks](dcfr-active-2026-12-31.md)
and the [previous DCFR results and 25 BB comparison](dcfr-expanded-2026-12-31.md). The measurements below document
the earlier selective schedule at `9d887e212`.

### Original expanded games

The first nine cases use A♣ J♦ 7♥ and the same chart inputs as the Compact measurements below. The final case uses 2♥ 2♦ 2♣ and a loose-aggressive button to exercise the smaller raise above 1,810 combos. Each case ran once in a foreground, cross-origin-isolated tab in headless Chrome 159 on an Apple M5 with 16 GiB. The cases ran serially with fresh setup and threaded WASM workers.

The size column gives the **extra flop bet / regular raise** as percentages of pot and pot after calling. Solve time runs from starting the solver worker through planning, training, f64 qualification and the first usable root view. It excludes chart preparation, UI painting and optional replay. After check times a separate request for the IP view without further training. WASM memory excludes the browser's other allocations.

| BB | Pot | Read | OOP / IP combos | Bet / raise | Solve (s) | Updates | NashConv | After check (ms) | WASM MiB |
| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 100 | Single-raised | Baseline | 621 / 948 | 150% / 50% | 89.64 | 122 | 0.4702% | 1.9 | 2795 |
| 200 | Single-raised | Baseline | 778 / 993 | 150% / 50% | 162.25 | 170 | 0.4819% | 1.9 | 3353 |
| 100 | 3-bet | Baseline | 324 / 320 | 150% / 37.5% | 70.89 | 128 | 0.4412% | 0.6 | 1069 |
| 200 | 3-bet | Baseline | 284 / 354 | 150% / 50% | 109.64 | 152 | 0.4596% | 0.8 | 1376 |
| 100 | 4-bet | Baseline | 144 / 141 | 12.5% / 50% | 22.89 | 116 | 0.4298% | 0.5 | 325 |
| 200 | 4-bet | Baseline | 131 / 156 | 150% / 37.5% | 30.82 | 120 | 0.4286% | 0.8 | 392 |
| 100 | 5-bet | Baseline | 130 / 18 | 10% / 10% | 2.59 | 88 | 0.0342% | 0.2 | 82 |
| 200 | 5-bet | Baseline | 95 / 120 | 12.5% / 25% | 16.83 | 116 | 0.3870% | 0.4 | 259 |
| 200 | 3-bet | LAG BB | 304 / 354 | 150% / 50% | 112.94 | 144 | 0.4716% | 0.8 | 1416 |
| 200 | Single-raised | LAG BTN | 831 / 1149 | 150% / 33.33% | 155.56 | 182 | 0.4923% | 2.0 | 2979 |

All ten games met 0.5% expanded-tree NashConv with ten compute lanes. Chart preparation took 9.7–31.5 ms. A separate navigation pass recorded the first check, both seats' responses to every non-all-in bet and the original bettors' responses to every legal non-all-in raise. Those requests together took 0.09–3.25 seconds per game, including the first check. The 96 recorded views include the ten roots. Latency on a new board or device can differ.

The extra actions affected play. In the 100 BB 3-bet pot, OOP opened to 30 BB on 25.94% of weighted deals. After OOP checked, IP bet 30 BB on another 1.11% of all deals. A regular flop raise by either player occurred on 9.71% of deals across both opening sizes. These are sums of public path probabilities from the frozen strategy. They do not estimate a win rate or the cost of omitting a size.

Only the 100 BB 5-bet case took under ten seconds. In the 200 BB baseline single-raised case, training accounted for 153.42 seconds and qualification for 6.73 seconds. The expanded game used 3,353 MiB of WASM linear memory and took 162.25 seconds, compared with the earlier 40.05-second Compact measurement. Both runs used all 778 OOP and 993 IP combos. They solve different betting games, so the percentages alone cannot rank their strategies against a common opponent.

### Reproduction

1. To reproduce the original schedule, run `npm run build` at `9d887e212` and serve it with `npm start`.
2. Run `node scripts/postflop/deep-benchmark-input.mjs --expanded`. Execute its output on that build's origin in an isolated foreground Chrome tab with cross-origin isolation. Avoid overlapping builds or benchmarks.
3. Wait for `globalThis.deepReport.pending` to be false. Check the report and each row for errors. The [runner](../../scripts/postflop/deep-benchmark.js) records the game, worker options, timings, memory, qualification values and frozen views. To retain a run, gzip the JSON representation of the completed report.
4. Run `npx vitest run lib/postflop/full-range-expansion.test.ts lib/postflop/full-range-expanded-verification.test.ts lib/postflop/expanded-full-range-benchmark.test.ts`. These check the [committed measurements](../../data/postflop/expanded-full-range-studies-2026-12-31.json.gz), including chart reconstruction, legal actions, best-response arithmetic and blocker-conditioned reach after both players' bets and raises. They do not repeat training.
5. Run `cargo test --release --locked --manifest-path postflop-core/Cargo.toml --features allocation-tracking,parallel --test expanded_full_range` for an independent pairwise response calculation on a smaller weighted flop, short all-ins and replay identity. The separate 1,176-by-1,176 test in that file checks an allocation plan only.

## Compact full-range browser WASM measurements

One production run per case used Ac Jd 7h in a foreground, cross-origin-isolated tab in headless Chrome 159 on an Apple M5 with 16 GiB and ten compute lanes. The cases ran serially. Each started a fresh range worker, then a fresh threaded WASM solver with a 2 GiB limit. Setup measures chart expansion and its reply. Solve includes worker startup, planning, training, complete qualification and delivery of the root view. After check measures navigation to IP on that same frozen policy. These are worker round trips. UI painting, optional replay and expanded-tree audits are outside the timings.

| BB | Pot | Read | OOP / IP combos | Setup (ms) | Solve (s) | Updates | NashConv | After check (ms) |
| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 100 | Single-raised | Baseline | 621 / 948 | 10.7 | 28.03 | 106 | 0.4780% | 1.5 |
| 200 | Single-raised | Baseline | 778 / 993 | 12.8 | 40.05 | 126 | 0.4565% | 1.5 |
| 100 | 3-bet | Baseline | 324 / 320 | 11.8 | 41.90 | 128 | 0.3854% | 0.4 |
| 200 | 3-bet | Baseline | 284 / 354 | 12.2 | 59.97 | 192 | 0.3839% | 0.5 |
| 100 | 4-bet | Baseline | 144 / 141 | 8.7 | 5.60 | 64 | 0.4736% | 0.3 |
| 200 | 4-bet | Baseline | 131 / 156 | 8.3 | 13.76 | 128 | 0.4135% | 0.3 |
| 100 | 5-bet | Baseline | 130 / 18 | 8.0 | 0.38 | 24 | 0.3324% | 0.1 |
| 200 | 5-bet | Baseline | 95 / 120 | 8.8 | 6.21 | 96 | 0.4262% | 0.3 |
| 200 | 3-bet | LAG | 304 / 354 | 9.3 | 53.79 | 160 | 0.4041% | 0.5 |

In the 100 BB single-raised pot, the chart opens A6o and A2s on the button and calls with both in the big blind. The club ace on the board leaves nine offsuit A6 combos and three suited A2 combos per side. They have full input weight. The big blind’s share of the blocker-conditioned range is 1.66% for A6o and 0.568% for A2s. Gaps can still occur when a hand took a different action preflop.

A separate browser decision check for Ad 6c in this game showed a maximum EV drift of 0.030 BB and maximum frequency drift of 1.29 percentage points. The largest gain over its mix was below 0.001 BB. This one decision passed its local tolerances. The absolute EV and frequency differences can be larger at other decisions.

Three of nine solves finished in under ten seconds. Training accounted for 25.22 of 28.03 seconds and 37.06 of 40.05 seconds on the two single-raised flops. The 200 BB baseline three-bet pot needed 53.03 seconds in training and 6.77 seconds in qualification. The largest reported WASM memory was 1,550 MiB. This excludes the browser’s other allocations.

The 100 BB five-bet caller has only 18 unblocked combos in the chart. This is the entire range at that decision. Large ranges can take substantially longer than ten seconds. Each row measures one board and one trial, so these timings cannot establish a latency guarantee across devices or boards.

### Reproduction

1. Build the application with `npm run build` and serve it with `npm start`.
2. Run `node scripts/postflop/deep-benchmark-input.mjs` to generate the command for that build.
3. Run the output on the production origin in an isolated foreground Chrome tab with cross-origin isolation and no concurrent benchmark or build. The [runner](../../scripts/postflop/deep-benchmark.js) records the object in `globalThis.deepReport`. Wait for `pending` to become false and check every row for errors.
4. Run `npx vitest run lib/postflop/full-range-verification.test.ts lib/postflop/full-range-benchmark.test.ts`. These tests check the [committed results](../../data/postflop/full-range-studies-2026-12-31.json.gz) against the charts, core game identity, best-response arithmetic, exact root weights and the IP range after a check.

## Archived v1 browser measurements

These [earlier trials](../../data/postflop/deep-studies-2026-12-31.json.gz) used the old charts and combo limits. The [frozen game inputs](../../data/postflop/deep-inputs-v1.json.gz) keep replay and identity tests independent of the retired sampler. To reproduce the old measurements use commit `93a04dd31`. The following timings and strategy observations apply only to that version.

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
