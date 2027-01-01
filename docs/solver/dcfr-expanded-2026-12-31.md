# Full-range DCFR on expanded flop trees

All twelve games qualified at **0.5% expanded-tree NashConv or better**.
Three returned a strategy in under ten seconds on the first run with
their final settings. The broad single-raised ranges still took 54–195
seconds, including the two 25 BB tests. The largest observed gain in a
3-bet game was 31%. Two 200 BB single-raised cases took longer than the
previous measurements even after restoring their previous schedule.

## Browser results

Each time runs from creating a fresh worker through receiving a qualified root
strategy. It includes startup, planning, training and every qualification
attempt. It excludes preparation of the chart inputs, painting the interface,
navigation and optional checks of additional off-tree sizes. The last two
phase columns show parts of the new total. A positive percentage means
less elapsed time than the previous worker for that same game.

| BB | Pot | OOP / IP combos | Previous s | New s | Time saved | Updates | Training s | Qualification s | NashConv |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 100 | Single-raised | 621 / 948 | 89.64 | 78.43 | +12.5% | 122 → 110 | 70.91 | 6.22 | 0.4881% |
| 200 | Single-raised | 778 / 993 | 162.25 | 194.94 | -20.2% | 170 → 170 | 184.00 | 8.73 | 0.4819% |
| 100 | 3-bet | 324 / 320 | 70.89 | 48.91 | +31.0% | 128 → 124 | 45.70 | 2.49 | 0.4586% |
| 200 | 3-bet | 284 / 354 | 109.64 | 86.60 | +21.0% | 152 → 152 | 82.03 | 3.48 | 0.4672% |
| 100 | 4-bet | 144 / 141 | 22.89 | 8.28 | +63.8% | 116 → 104 | 7.68 | 0.33 | 0.4688% |
| 200 | 4-bet | 131 / 156 | 30.82 | 20.41 | +33.8% | 120 → 108 | 19.24 | 0.81 | 0.4791% |
| 100 | 5-bet | 130 / 18 | 2.59 | 0.75 | +71.0% | 88 → 32 | 0.51 | 0.08 | 0.3196% |
| 200 | 5-bet | 95 / 120 | 16.83 | 7.51 | +55.3% | 116 → 108 | 6.87 | 0.39 | 0.4673% |
| 200 | 3-bet LAG | 304 / 354 | 112.94 | 80.37 | +28.8% | 144 → 136 | 75.71 | 3.78 | 0.4682% |
| 200 | Single-raised LAG | 831 / 1149 | 155.56 | 175.95 | -13.1% | 182 → 182 | 163.56 | 10.27 | 0.4923% |
| 25 | Single-raised | 621 / 948 | 63.40 | 54.39 | +14.2% | 102 → 102 | 49.07 | 4.33 | 0.4884% |
| 25 | Single-raised | 778 / 993 | 88.65 | 89.05 | -0.5% | 110 → 110 | 81.28 | 6.06 | 0.4909% |

The board was A♣ J♦ 7♥ except in the 200 BB single-raised loose-aggressive
case, which used 2♥ 2♦ 2♣. The two LAG cases widened the big blind in
the 3-bet pot and the button in the single-raised pot. Each row uses every
positive-weight combo that survives the board. Neither seat's range was
sampled. These ranges come from the weighted heads-up preflop charts.
The results do not certify those preflop charts or every possible board.

Training remains the largest cost. The 100 BB single-raised game
had 658,058,997 combo-action cells. It spent 70.91 s training over 110
updates and 6.22 s checking the strategy. Even excluding all startup and
qualification, ten seconds would allow just 91 ms per update, compared
with the observed 645 ms. The 200 BB baseline game spent 184.00 s
training and 8.73 s on checks. The 200 BB LAG single-raised game spent
10.27 s in checks alone. Both the number of updates and the cost of
the full passes matter at this scale.

Across the twelve measurements, the first request for the opponent's
strategy after checking took at most 2.61 ms. The largest reported WASM
linear memory was 3,353 MiB. This excludes the browser's other allocations.

## What changes at 25 BB

Both players start the hand with 25 BB, put in 2.5 BB each preflop and
arrive with 22.5 BB each behind a 5 BB pot. The first shallow game
reuses the 100 BB ranges and the second reuses the 200 BB ranges. We
held the cards, weights, pot, bet fractions and raise rules fixed. The
explicit all-in targets move to the new effective stack. For example,
a 7.5 BB opening still permits a raise to 17.5 BB or a shove to 22.5 BB.
Stacks cap some later actions, so the game can have fewer decision rows.

| Constant ranges | Deeper solve | 25 BB solve | Less time | Fewer combo-action cells |
| --- | ---: | ---: | ---: | ---: |
| 621 / 948 combos from 100 BB | 78.43 s | 54.39 s | 24.04 s (30.7%) | 29.2% |
| 778 / 993 combos from 200 BB | 194.94 s | 89.05 s | 105.90 s (54.3%) | 33.7% |

These comparisons use the final worker selection for each depth. The
second changes schedules as well as stacks. The first series, using
cycle at every depth, recorded 98.97 s vs 82.46 s and 199.70 s vs
97.78 s respectively. Those shallow solves came last in that series.
The stack comparison is distinct from comparing old and new code at
25 BB. At the same short depth the new worker saved 14.2% on the first
range pair and took 0.5% longer on the second.

The figures describe two fixed pairs of ranges. The app still ships
100 and 200 BB preflop charts. A dedicated 25 BB chart could give
different timings.

## Implementation and verification

The [new schedule](postflop-core-contract.md) puts up to nine strategic
flop histories into one queue, grouped by turn card. It reuses exact
runout counts for forced flop all-ins and can price sparse turn all-ins
using just the nonzero opposing weights. River nodes with only a shove
or an all-in raise over an ordinary bet have dedicated packed updates.
The regret prior on later streets is smaller in deep games. Very short
stacks on small trees get an earlier opportunity to qualify. When raises
are limited to the flop and the effective stack exceeds
twenty starting pots, the worker keeps the previous selective schedule.
It is also available for replay or when the new queue exceeds the
memory budget. This schedule can use a subset of rows to order jobs,
but all jobs and all private combos still enter training and qualification.

Qualification computes both best responses against the frozen strategy
with double-precision values. The sum of the two gains must be at most
0.005 times the starting pot before the worker serves the strategy.
This covers all legal actions and runouts in the selected
[expanded tree](deep-heads-up.md#choosing-the-betting-menu), including
the extra flop sizes and raises. A wager outside that menu requires a
separate audit.

## Measurement method

The production build ran in foreground, cross-origin-isolated headless
Chrome 159 on an Apple M5 with 16 GiB and ten compute lanes. No other
builds, tests or benchmarks ran during measurement. The ten deep controls
come from the [original browser run](deep-heads-up.md#original-expanded-games)
at `9d887e212`. The [25 BB controls](../../data/postflop/expanded-speed-25bb-before-2026-12-31.json.gz)
used the same previous implementation. The [initial cycle trial](../../data/postflop/expanded-speed-2026-12-31.json.gz)
uses the same game keys and quality target as the corresponding controls.
The previous deep series began with the two single-raised games. The initial cycle
series ran 100 BB games from 5-bet through single-raised, then 200 BB games
from single-raised through 5-bet, the two opponent variants and the two
25 BB cases. Single observations in a sequence can vary with sustained
CPU load. They do not establish median or tail latency.

### Changes after the first run

The cycle trial used one schedule for all twelve games. All qualified.
The 200 BB baseline single-raised game needed 186 updates and 199.70 s,
up from 170 and 162.25 s. Its LAG variant took 186 and 171.74 s, up
from 182 and 155.56 s. Neither game has all-in raises on the river.
Both stay on the original schedule. Timing differences for those two
rows reflect run conditions and the rebuilt worker. They should not
be attributed to faster convergence.

The first run also spent 11.97 s on the 100 BB 4-bet game and 11.46 s
on the 200 BB 5-bet game. Both missed at 88 updates. The worker now
starts checks at 104 for narrow charts with one to two pots behind
and more than ten million projected cells. This rule is calibrated
on these two examples and can miss the threshold on other boards.

The main table uses [deep single-raised](../../data/postflop/expanded-speed-pair-2026-12-31.json.gz),
[25 BB](../../data/postflop/expanded-speed-short-2026-12-31.json.gz)
and [narrow](../../data/postflop/expanded-speed-narrow-2026-12-31.json.gz)
follow-ups for those seven games and the initial trial for the other
five games, whose settings did not change. We allowed at least 60 s
without tests or other solves before each follow-up group. The 100 BB
single-raised, both 25 BB and 100 BB 4-bet follow-ups reproduced their
trial snapshots and both views exactly. The 200 BB single-raised cases
reproduced the earlier selective snapshots and views. The 200 BB 5-bet
game missed at 104, qualified at 108 and therefore returned a different
strategy than the 120-update trial.

We then [repeated both narrow games three times](../../data/postflop/expanded-speed-repeated-2026-12-31.json.gz)
in alternating order with fresh workers and no pauses. The 100 BB 4-bet
runs took 8.30, 9.32 and 9.66 s. The 200 BB 5-bet runs took 7.39, 7.74
and 7.91 s. All six delivered the same respective snapshots and views
as the first run under the revised settings.

### Reproduction

1. After portable source changes, run `npm run build:postflop-core:threaded`.
   Run `npm run build`, then `npm start` to serve the production app.
2. Run the command below. Execute the emitted JavaScript on the production
   Solver origin in an isolated foreground Chrome tab with cross-origin
   isolation enabled. The [runner](../../scripts/postflop/expanded-speed.js)
   starts a fresh threaded worker for each input and terminates it after
   the first post-check view.

   ```sh
   node scripts/postflop/expanded-speed-input.mjs \
     100-fiveBet 100-fourBet 100-threeBet 100-single \
     200-single 200-threeBet 200-fourBet 200-fiveBet \
     200-threeBet-lag 200-single-lag 25-single-100 25-single-200
   ```

3. Wait for `globalThis.expandedSpeedReport.pending` to become false.
   Inspect both the report and individual rows for errors. Save the JSON
   report with gzip. To reproduce the follow-ups, run the same command separately with
   `100-single 200-single 200-single-lag`, `25-single-100 25-single-200`
   or `100-fourBet 200-fiveBet` as the only arguments. Add `--repeats 3`
   for the repeated narrow run. The final worker
   selects the schedule and checkpoint rules described above. The original
   twelve-case trial predates those rules.
4. Run `npx vitest run lib/postflop/expanded-speed-benchmark.test.ts`
   to verify the saved measurements. The test reconstructs the games and
   legal actions with scalar WASM, checks precise gains and memory, and
   verifies both range posteriors, including blockers after check.
5. Run `cargo test --release --locked --manifest-path postflop-core/Cargo.toml --features allocation-tracking,parallel --test expanded_full_range`.
   It checks a small weighted game against an independent pairwise evaluator,
   compares serial and threaded traversal, and tests planning for a separate
   1,176-by-1,176 game. That last check does not time a solve.
