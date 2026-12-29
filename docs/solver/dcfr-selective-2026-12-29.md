# Parallel payoff evaluation and selective river averaging

The full-range production worker used 106 updates to reach
**0.4927% NashConv** on the 100 BB test game. It took 34.61
seconds when run alone and 37.33 seconds after the smaller solves.
Both times exceed ten seconds. Compared with the previous production
worker in this session, the selective worker saved 4.8%, 11.5% and
6.3% in ascending range order.

## Production browser measurements

Each row compares fresh workers on the same game, in increasing order
of range size. A positive saving means the selective worker finished sooner.

| Hands each | Adaptive (s) | Selective (s) | Time saved | Updates | NashConv / pot | WASM MiB |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 512 | 11.413 | 10.863 | 4.8% | 88 → 88 | 0.4805% | 742.7 |
| 768 | 21.863 | 19.358 | 11.5% | 100 → 98 | 0.4924% | 1,115.5 |
| 1,176 | 39.847 | 37.331 | 6.3% | 108 → 106 | 0.4927% | 1,662.8 |

| Hands each | Setup (s) | Training (s) | Qualification (s) | Adaptive ms/update | Selective ms/update |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 512 | 0.504 | 9.440 | 0.898 | 113.8 | 107.3 |
| 768 | 0.762 | 17.267 | 1.310 | 198.1 | 176.2 |
| 1,176 | 1.204 | 34.157 | 1.942 | 339.1 | 322.2 |

We also ran each 1,176-hand game alone in reverse version order.
The [previous version](dcfr-adaptive-2026-12-28.md) took 36.53 seconds
and selective took 34.61. Each reproduced the full snapshot from
its own series, including the strategy key and both best responses.

The elapsed times include worker creation through qualified root delivery.
Setup, training and verification exclude some messaging overhead.
The development form took 35.87 seconds to display the full-range
strategy after keyboard submission. Opening Check and repeating it
in the production worker took 1.66 ms and 1.27 ms.

The same 10-core Apple M5 with 16 GiB ran both builds in isolated,
foreground headless Chrome. The worker used ten lanes, an explicit
2 GiB budget, identical ranges and cross-origin isolation. The comparison
ran the previous series first and the new series second, then the new
and previous standalone games. We left 60 seconds free of other
benchmarks, tests and builds before each series or standalone game.
One observation per condition cannot establish typical or tail latency.

## What changed

- Turn jobs already ran in parallel. The coordinator now computes
  compatible masses for eligible cached flop all-ins and adds four
  disjoint sets of payoff rows per all-in to the same queue. They can
  run alongside turn jobs. Each row keeps its original f64 sum order.
- The threaded river kernel loads pairs of opponent hands, preserves
  card and rank reduction order, and converts ordinary payoff outputs
  in SIMD pairs. Low-mass cancellation still uses the correction path.
- After recording the first policy, direct river subtrees rotate in
  three groups during updates 2–43. A selected group records three
  times its normal average contribution. The other two discount their
  existing mass by updating the node scale. Each eligible subtree avoids
  28 average-table updates over these 42 iterations. All groups record normally from update 44.
  This sampling changes the average. Both seats still compute every
  payoff and update every regret using the current reaches.
- In the frozen f64 audit, a forced runout leaves no strategic choice.
  Its profile and best-response vectors are identical and can share
  one computation. The evaluator normalizes packed averages in f64
  SIMD pairs. Strategic continuations still require full best responses.

The [core contract](postflop-core-contract.md) describes the supported
shapes, fallbacks and replay IDs. The queue remains within its original
2 MiB allowance. The change adds no per-hand history table.

## Why keep full regret updates

On a separate 64-hand native fixture, 48 full iterations reached 2.19%
NashConv. At comparable river work, 96 iterations sampling half the
river cards reached 4.72%. Correcting the estimate with exact checkdown
values reached 4.43%. A second experiment skipped half of late river
table updates, then used the next sample for the missed work. At
128 iterations it reached 3.53% against 0.418% for the full update.
Both alternatives were rejected. The 64-hand tests explicitly selected
the compact training path for comparison. The browser normally routes
this width to a different schedule.

On the 512-hand browser fixture, the previous schedule at 44 iterations
had identical frozen quality before and after the parallel payoff changes.
Selective averaging at that point left 2.3443% NashConv versus 1.5816%
for the previous schedule. With all 1,176 hands, the gap at update 44
was still 3.01% of the starting pot. Early averages can be worse, so
the worker only serves a strategy once the complete policy qualifies.
The combined timing results include new audit intervals and cannot
attribute savings to any one optimization.

## Exact qualification and remaining cost

| Hands each | Early native check | End of rotation + 1 | Last sampled miss | First sampled pass |
| ---: | ---: | ---: | ---: | ---: |
| 512 | 16 at 18.2388% | 44 at 2.3443% | 86 at 0.5033% | 88 at 0.4805% |
| 768 | 16 at 17.2041% | 44 at 2.9876% | 96 at 0.5115% | 98 at 0.4924% |
| 1,176 | 16 at 18.0883% | 44 at 3.0104% | 104 at 0.5096% | 106 at 0.4927% |

The initial worker check intervals were calibrated on these games.
The earlier version used coarser intervals. The first sampled pass
does not establish the earliest possible crossing. A miss requires
further training and another exact check. Every reported browser
snapshot matches the native ten-lane replay.

Full-range training took 34.16 seconds (91.5% of the series run).
Holding other costs fixed would leave 6.83 seconds for training
to meet ten seconds. That would require 64.4 ms per update compared
with 322.2 ms measured. Even the standalone run at 297.8 ms
per update could fit only about 23 updates in its remaining budget.

## Reproduction

1. Use the [wide fixture recipe](dcfr-compact-2026-12-27.md#reproducing-the-study).
   Ac Jd 7h has a 2 BB pot and stacks of 100 BB. Each street allows
   one 1 BB bet and an all-in, with no raises. The smaller ranges are
   deterministic subsets of all 49 × 48 / 2 legal combinations. The
   0.5% target means the sum of both gains must be at most 0.010 BB
   in this tree. It does not cover additional bet sizes.
2. Compare production builds at `9d7c4b4b6` and this revision with
   `scripts/postflop/browser-benchmark.js`, navigation enabled, one
   trial per width and a 600-second limit. Use the order above.
3. Run the release `river` binary with the parallel feature and
   `RAYON_NUM_THREADS=9`, the same game, options and reported iterations,
   and `trainingSchedule` set to `wide-flop-selective`.
4. Run `node --test scripts/postflop/dcfr-selective.test.mjs` to check
   the [measurements](../../data/postflop/dcfr-selective-2026-12-29.json),
   previous strategy keys, full-game dimensions, deviation gains,
   memory bounds and rejected alternatives.
