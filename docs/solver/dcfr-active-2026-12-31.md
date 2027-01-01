# Selective turn updates on expanded chart trees

**The wide flops still exceed ten seconds.** All twelve final cold
solves passed the 0.5% expanded-tree target with the original weighted
ranges. The six alternating four-bet and five-bet solves took 7.52–9.17
seconds. The same 100 BB four-bet game took 11.00 seconds after sustained
load. The two single-raised flops took 77.56 and 153.50 seconds.

Measurements used threaded browser WASM with ten compute lanes in
headless Chrome 159 on an Apple M5 with 16 GiB. The cases ran serially
in the listed order. After the first series the machine had roughly a
minute of idle time before the alternating series.

## Production browser results

Each row is a new worker under the final schedule selection. The previous column uses the [archived production worker](dcfr-expanded-2026-12-31.md). Total time includes training and every full check.

| Starting depth and pot | OOP / IP combos | Schedule | Updates | Previous s | Total s | Training s | Checks s | NashConv |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 100 BB single-raised | 621 / 948 | cycle | 110 | 78.43 | 77.56 | 71.97 | 4.29 | 0.4881% |
| 200 BB single-raised | 778 / 993 | selective | 170 | 194.94 | 153.50 | 146.97 | 4.36 | 0.4819% |
| 100 BB three-bet | 324 / 320 | active | 124 | 48.91 | 41.80 | 40.05 | 0.96 | 0.4931% |
| 100 BB four-bet | 144 / 141 | active | 92 | 8.28 | 11.00 | 10.31 | 0.32 | 0.4530% |
| 200 BB four-bet | 131 / 156 | active | 104 | 20.41 | 21.04 | 20.19 | 0.44 | 0.4692% |
| 200 BB three-bet | 284 / 354 | active | 148 | 86.60 | 63.75 | 60.65 | 2.21 | 0.4947% |

### Back-to-back solves

A separate series alternated these two cases three times. Each game reproduced the same strategy key across all three solves.

| Game | OOP / IP combos | Previous median s | Trial 1 s | Trial 2 s | Trial 3 s | Median s | Updates | NashConv |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 100 BB four-bet | 144 / 141 | 9.32 | 8.00 | 8.75 | 9.17 | 8.75 | 92 | 0.4530% |
| 200 BB five-bet | 95 / 120 | 7.74 | 7.52 | 7.80 | 8.29 | 7.80 | 108 | 0.4445% |

The first navigation request after checking took under 2.46 ms across
these runs. The 8.28-second previous four-bet observation was from a
separate short series. Use the previous [back-to-back
measurements](../../data/postflop/expanded-speed-repeated-2026-12-31.json.gz)
for the median comparison. The 200 BB four-bet game took 0.63 s longer
than before. Its update count fell from 108 to 104, but each update took
longer on this run.

## The remaining limit

Both shipped single-raised results reproduced the prior strategy key
and every field of the full quality record. Verification time fell from
6.22 to 4.29 seconds at 100 BB and from 8.73 to 4.36 at 200 BB. These
totals include both the change in check count and the paired evaluator.
The earlier 200 BB run also took 184.00 s for training, compared with
146.97 s here for the same 170 updates. The strategy and update count
are identical. Machine speed and run order affect that comparison.

At 100 BB, subtracting observed non-training work from a ten-second
budget leaves 4.40 seconds of training time. With 110 iterations,
the mean update would have to fall from **654 ms to 40 ms**. At
200 BB the equivalent target is **20 ms**, compared with **865 ms**
observed. For each of those games the current non-training portion
already exceeds five seconds. These estimates apply to this machine
and implementation. They do not bound other algorithms.

The next experiment worth distinguishing from a cold DCFR solve is
a reusable approximate policy that predicts both players' initial
strategies from the board, ranges, pot and betting history. Initialize
the average with correct reach weights and measure the full-tree gap
before any further training. A seed would need to generalize to held-out
ranges and boards. The current solver has no such trained model for
these expanded games. A repeated query that loads a saved solution
should be measured separately.

## Dispatch decision

Forcing selective turn updates on every expanded chart took **104.38 s**
on the 100 BB single-raised tree and **208.14 s** at 200 BB. Both passed,
at 0.3235% and 0.4940%. They needed 176 and 220 updates, compared with
110 and 170 on the earlier schedules. The 100 BB trial averaged 547 ms
of training per update, down from 645 ms in the archived run. That saving
was too small to cover the extra 66 updates. The earlier controls and
the new trials used different sessions on the same machine.

The shipped worker keeps cycle training for the 100 BB single-raised
chart and selective river averaging for the 200 BB one. It avoids the
known unsuccessful early checkpoint on each. Both can use paired river
verification. A miss still schedules another exact check. The active
turn schedule is enabled for the raised chart shape with global all-ins
and more than half a pot behind, subject to memory preflight.

In the initial active trial, the 100 BB three-bet and four-bet games
finished in 48.37 s and 11.49 s after the two wide runs. In a second
trial, the 200 BB five-bet and four-bet games took 9.52 s and 22.47 s.
They missed the initial check at 92 updates and passed at 108 and 104.
Those results informed the first-check timing for narrow charts. These
are empirical settings. A different board or range can take longer.

## What was held fixed

These are cold solves of weighted heads-up chart ranges on A♣ J♦ 7♥.
The browser starts a fresh worker for each game and waits for a qualified
root view. The total includes preparation, training, every exact check,
strategy identity and the first view. It excludes chart setup, painting,
subsequent navigation and optional audits of sizes outside this tree.
The comparison uses the same game keys as the
[previous worker](dcfr-expanded-2026-12-31.md). Only the training schedule,
work order, and evaluation implementation can change. Clock times depend
on load and run order. Single observations are not latency guarantees.

Both players keep every legal positive-weight combo from the charts.
The check enumerates the modeled bets and raises, private ranges and all
legal public cards. It sums both players’ best-response gains over the
frozen profile in f64 and divides by the starting pot. A value at or below
0.005 is required. This covers the expanded finite menu only. The
preflop priors and unmodeled bets have no such guarantee.

**Local convergence.** After the 6.25 BB opening on the 100 BB four-bet
flop, the Solver replayed the exact strategy and checked A♦8♣ at later
qualified checkpoints. Call frequency changed from 72.83% to 72.03%.
Call EV moved from 15.710 to 15.183 BB, outside the 0.10 BB local
tolerance. The largest modeled gain over the mix was 0.010 BB. Keep the
decision check available even when the whole game qualifies.

## What changed

The [active schedule](postflop-core-contract.md) updates every turn job
during the first 44 iterations. Between iterations 45 and 119, it can
defer a complete turn continuation for a single iteration on a rare
opponent line. It never drops an individual combo. The solver rescales
the previous conditional value with the exact current blocker-compatible
opponent mass for each hand. It refreshes on newly supported hands,
alternates eligible turns, and corrects averaging on the next visit.
The stale conditional value and the compensation for a missed contribution
are approximations used only during training. Every turn job runs from
iteration 120 onward. Qualification can happen earlier because it always
walks the complete frozen game. Flop and turn opening decisions back up
their updated policy using already-computed child values.

For compatible rivers the verifier prices pairs of wagers together.
Separate tests compare the individual f64 values to the original recursion.
The new strategy identity hashes the packed average representation after
validating the normalized policy. It reads roughly a quarter as many bytes
of action data for hashing. Existing strategy versions replay with their
original formats.

## Why more skipping did not solve the wide games

These development probes used the native solver for convergence checks.
They did not measure browser performance. The 100 BB four-bet chart
contains 144 and 141 private combinations. A diagnostic run counted
2,602 deferred jobs out of 81,144 possible seat/history/turn updates
through iteration 92. Only 3.2% were eligible and reused. Job costs vary.

| Training experiment | Game at 100 BB | Update | Full NashConv |
| --- | --- | ---: | ---: |
| Previous training | Four-bet | 100 | 0.5091% |
| Fresh opening backup alone | Four-bet | 92 | 0.4816% |
| Fresh backup and limited turn deferrals | Four-bet | 92 | 0.4530% |
| Rotate a quarter of river cards early, then restore full sweeps | Four-bet | 128 | 0.5046% |
| Half of turn jobs early, then restore full sweeps | Four-bet | 128 | 0.6633% |
| Reach-conditioned equity seed and fresh backup | Four-bet | 96 | 0.6047% |
| Early river rotation and fresh backup | Single-raised | 136 | 0.6754% |
| Active schedule at a short horizon | Single-raised | 12 | 72.5885% |

The four-bet game benefits from both a lower update count and selective
work. Larger deferrals reduced work per update but required extra updates
to repair inaccurate continuation values. The wide game also has a large
fixed training cost. There are roughly 658 million combo-action cells in
the 100 BB single-raised tree. Reading and writing both 16-bit arrays once
would move roughly 5.26 GB of logical data. Actual transfers depend on
caches, deferred jobs, average rotation and opposing-policy reads.

A separate stress check substituted all 1,176 legal combos on **both**
sides of each expanded single-raised tree while retaining its betting
menu. The active ten-lane preflight estimated 4,712,789,226 and
4,993,780,074 bytes at 100 and 200 BB respectively. Both exceed the
4,000,000,000-byte budget. Those games have no solve-time result. The
weighted chart games in the table use their entire original support.

## Reproduction

Build and serve the production app from the repository root with
`npm run build:postflop-core:threaded`, `npm run build` and `npm start`.
Use separate terminals for the server and input generation. Generate
the invocations **after** the production build so the worker URL matches.

```sh
node scripts/postflop/expanded-speed-input.mjs 100-single 200-single 100-threeBet 100-fourBet 200-fourBet 200-threeBet > /tmp/expanded.js
node scripts/postflop/expanded-speed-input.mjs --repeats 3 100-fourBet 200-fiveBet > /tmp/repeated.js
```

Run one generated invocation at a time on the app's production origin in
a foreground, cross-origin-isolated Chrome tab. Wait until
`expandedSpeedReport.pending` is false and save
`JSON.stringify(expandedSpeedReport)` before starting another run.
The scripts start a new threaded WASM worker for every solve. They check
the target, ranges, first view, post-check posterior and memory budget.
The timing excludes all test and build jobs.

The [production results](../../data/postflop/expanded-active-2026-12-31.json.gz)
and [three repeated pairs](../../data/postflop/expanded-active-narrow-2026-12-31.json.gz)
contain the exact game identities, strategy keys, timings and action rows.
The [initial trial](../../data/postflop/expanded-active-trial-2026-12-31.json.gz)
and [additional narrow trial](../../data/postflop/expanded-active-shallow-2026-12-31.json.gz)
record the earlier worker selection. It used active training throughout,
with first checks at 92 updates for the narrow games, 124 for three-bet,
108 for 100 BB single-raised and 164 for 200 BB single-raised.

Run `npx vitest run lib/postflop/expanded-speed-benchmark.test.ts`
to verify the receipts. The tests recalculate both gains from the recorded
profile and response values. They reconstruct the original chart games
and check the policy and reach after checking. The separate Rust tests
compare a small weighted game against an independent pairwise oracle and
the paired river evaluator against the recursive evaluator on wide rows.
