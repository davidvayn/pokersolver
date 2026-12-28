# Compact DCFR through the full flop range

All 1,176 legal hands per player on Ac Jd 7h fit in the **2 GiB** browser
budget for this 100 BB study. With three board cards known, each player
has 49 × 48 / 2 possible private combinations. Both ranges include every
one, and the solver excludes incompatible private deals.

## Browser results

The pot starts at 2 BB. Each player has 100 BB behind. Each street
allows a 1 BB bet and an all-in, with no raises. The Standard threshold
is 0.5% of the starting pot, or **0.010 BB** for both deviation gains
combined. All ranges have unit weights. The smaller ranges use separate
deterministic samples per player.

| Hands per seat | Iterations | NashConv / pot | Worker (s) | Training (s) | Full checks (s) | Peak Rust (MiB) | WASM (MiB) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 384 | 112 | 0.4930% | 17.565 | 16.461 | 0.713 | 544.7 | 562.6 |
| 512 | 112 | 0.4752% | 24.352 | 22.981 | 0.883 | 718.8 | 742.7 |
| 768 | 112 | 0.4800% | 47.239 | 44.527 | 1.861 | 1,077.0 | 1,115.6 |
| 1,176 | 116 | 0.4950% | 77.801 | 72.852 | 3.388 | 1,606.9 | 1,663.0 |

At 384 hands the same game took 80.452 s and 320 iterations on
the previous release. This run took 17.565 s and 112 iterations,
a 4.58× speedup across sessions. Tracked Rust allocations fell
from 1,799.9 to 544.7 MiB. All three larger widths
exceeded the old 2 GiB preflight budget even for serial execution.

Each timing covers one fresh worker from construction through delivery
of a qualified root view. A foreground, cross-origin-isolated Chrome 159
tab ran the production worker on a 10-core Apple M5 with 16 GiB of RAM.
The four runs used ten lanes, in increasing order of width, without
concurrent tests or builds. The timings exclude React and form parsing.
They describe this laptop and betting tree. A single run per width cannot
establish a tail latency or a reliable ten-second target.

In the full-range worker, opening Check took 1.68 ms and repeating it
took 0.88 ms. A separate development-server run with `random` for both
ranges took 76.220 s from form submission to a usable frame. Its game
and strategy keys matched the production worker.

The [measurement file](../../data/postflop/dcfr-compact-2026-12-27.json)
contains exact ranges, module digests, game and strategy keys, phase
timings, both best-response values, memory projections and native checks.
The complete final snapshots matched native Rust at the same iterations.
The quality bound covers the selected betting tree. A player allowed to
use additional bet sizes or raises may gain more.

## What fits in memory

The full game retains 350,946,624 hand-action cells over 338,654 public
nodes. At 16 bytes per cell, the two dense tables alone would require
5.23 GiB. The new tables use four bytes per cell, about 1.31 GiB, plus
two f64 scales per node. The 10-lane plan includes all-in counts, strength
and blocker indexes, temporary buffers, initialization and verification.
Its projection is 1,984,654,894 bytes. The previous serial layout projected
5,876,698,368 bytes and refused this game. Reported Rust peaks measure
tracked allocations. WASM memory is the linear buffer at delivery.
Neither includes the entire Chrome process.

The [compact schedule](postflop-core-contract.md) stores signed regrets
and square-root encoded average masses as 16-bit integers. It expands a
small region into per-lane scratch and writes each player's rows once
on that player's update. The training path can batch five river outcomes
through the full range and reuse integer all-in counts. Earlier schedules
keep their replay identities.

Quantization can change action frequencies. For each check, the solver
normalizes the squared average codes in f64, visits all legal cards and
actions, and computes both best responses to the actual frozen policy.
Navigation and strategy hashing use those same probabilities. A missed
check continues training.

## Reproducing the study

1. Run `npm run build:postflop-core:threaded`, `npm run test:postflop-core`
   and `npm run build` with the toolchains in the core README.
2. Serve the production worker and its WASM assets with the application's
   isolation headers. Load `scripts/postflop/browser-benchmark.js` in a
   foreground tab. For each width, copy the recorded game and assign
   `ranges` by mapping each seat's keys to `{comboKey, weight: 1}`. For
   1,176, enumerate every legal pair in ascending combo-key order.
3. Call `postflopBrowserBenchmark` with the production worker URL, the
   four fixtures in the listed order, recorded options, one repeat,
   navigation enabled and a 600,000 ms measurement limit. The limit is
   external to training. Read `postflopBenchmarkReport` after completion.
4. For native replay use the parallel release `river` binary with
   `RAYON_NUM_THREADS=9`, the same game and options, `trainingSchedule`
   set to `wide-flop-compact` and the measured final iteration count.
   Compare the entire snapshot, including the key and deviation gains.
5. To reproduce the full game in the Solver UI, select Flop through river,
   Standard, 2 GiB and Custom. Enter `random` for both ranges, configure
   the board, pot, stacks and bets above, and leave all-in enabled.
