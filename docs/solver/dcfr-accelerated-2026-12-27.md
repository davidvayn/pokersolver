# Accelerated DCFR on wide flops

The full 1,176-by-1,176 game reached the Standard quality target in
**67.04 seconds**. This misses the ten-second goal. Training accounted
for 61.11 seconds (91.2% of delivery time). A ten-second solve would
need about 6.70× higher overall throughput on this workload. Holding all
other phases fixed would leave 4.07 seconds for training.

## Production browser measurements

All three games use Ac Jd 7h with 100 BB behind a 2 BB pot. Each street
allows a 1 BB bet and all-in, with no raises. The [previous session](dcfr-compact-2026-12-27.md)
records the exact legal unit-weight ranges and sampling recipe. The full
case includes all 49 × 48 / 2 combinations per seat and 350,946,624 action
cells. The solver excludes incompatible private deals. The 0.5% limit
is 0.010 BB in total deviation gain across both seats.

| Hands each | Previous (s) | New (s) | Time saved | Iterations | NashConv / pot | WASM (MiB) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 512 | 24.352 | 18.917 | 22.3% | 112 | 0.4975% | 742.7 |
| 768 | 47.239 | 32.099 | 32.0% | 116 | 0.4712% | 1,115.6 |
| 1,176 | 77.801 | 67.042 | 13.8% | 120 | 0.4794% | 1,663.0 |

| Hands each | Preparation (s) | Training (s) | Qualification (s) | Previous training (ms/update) | New training (ms/update) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 512 | 0.457 | 17.324 | 1.111 | 205.2 | 154.7 |
| 768 | 0.768 | 28.872 | 2.429 | 397.6 | 248.9 |
| 1,176 | 1.516 | 61.113 | 4.370 | 628.0 | 509.3 |

Each measurement uses one fresh production worker on a 10-core Apple M5
with 16 GiB RAM. A foreground, cross-origin-isolated Chrome 159 tab ran
512, 768 and 1,176 consecutively in that order, with ten compute lanes
and an explicit 2 GiB working-memory budget. The new series started after
at least 45 seconds without test or build work. The comparison is between
sessions on the same machine. Temperature, system load and the browser
asset cache can affect timings. This is one run per size, insufficient to
estimate a percentile or establish a general latency guarantee.

The solve clock covers worker creation to delivery of the first qualified
root view. Phase times exclude some startup and message overhead. WASM
memory is the linear buffer size at delivery. The [measurements](../../data/postflop/dcfr-accelerated-2026-12-27.json)
also report tracked allocations, both best-response gains and separate
navigation times. Reading the full-range Check branch took 2.10 ms, then 1.18 ms
on repeat. A keyboard-submitted development form with both ranges set
to `random` reached a usable frame in 72.36 seconds. Its game and
strategy keys matched the production worker.

## Changes in the training loop

- Regret matching uses positive signed codes directly. All actions in the
  row have the same positive scale, which cancels on normalization.
- The common two-wager river expands only the acting player's updates.
  SIMD processes four hands at a time. Updated f32 values and their maxima
  share a pass before packing. Tiny positive average masses retain support.
- For wide indexed rivers the five-outcome evaluation streams sorted rank
  groups and accumulates blocker totals per card. Four wager reaches share
  f32 lanes. Checks and fold masses use f64. Near-total blocker cancellation
  uses direct sums over compatible hands.
- Four signed all-in counts are converted together in threaded WASM while
  preserving the scalar f64 reduction order.

The [accelerated schedule](postflop-core-contract.md) keeps the original
seed, discount rule, two walks per iteration and 112-update first check.
It uses the existing 16-bit layout and per-lane scratch. Rounding during
training can change action frequencies. Explicit compact replays retain
their former strategy identities.

## Verification and rejected experiments

Every delivered snapshot matched native Rust at the same iteration,
including the strategy key and both f64 best responses. A small
independent pairwise oracle cross-checks the frozen policy in the Rust
tests. The production solver visits every legal private hand, public card
and configured action. The quality bound applies only to this action tree.
Extra bet sizes and raises can increase both cost and deviation gains.

A diagnostic build rotated through subsets of the 48 river arrivals
while preserving full verification. Five variants on a 128-hand control
missed 0.010 BB after 128 updates. In the full-range trial, visiting six
of 48 arrivals per turn on each update took 10.48 seconds of training
alone at 112 updates and left **0.17322 BB** of NashConv (8.66% of pot).
That trial could not deliver a qualified result. A separate starting
strategy based on polarized betting bands also converged more slowly
than the previous seed on the 256-hand control. Neither change is enabled.

## Where the best response gains value

A separate native replay let each player deviate through a specified
street and then follow the frozen policy. At the chance boundary after
that street, the evaluator used the profile continuation value for the
best response. It still visited every later card. The unrestricted final
snapshot matched the browser solve.

| Updates | Flop only (BB) | Through turn (BB) | All streets (BB) | Share added by allowing river deviations |
| ---: | ---: | ---: | ---: | ---: |
| 32 | 0.005868 | 0.020541 | 0.092154 | 77.7% |
| 64 | 0.001509 | 0.005277 | 0.025107 | 79.0% |
| 112 | 0.000573 | 0.002276 | 0.010822 | 79.0% |
| 120 | 0.000536 | 0.002054 | 0.009587 | 78.6% |

These gains sum both players' improvements. The last column divides
the difference between the last two gains by full NashConv. The result
includes changes to earlier decisions made possible by the extra option.

At 64 iterations, the combined gain was below the threshold when
both players could deviate only through the turn.
Allowing river deviations pushed the total above 2.5 times the limit.
The next experiment should measure which turn histories contribute most
to this difference and whether prioritizing their river updates can
reduce time to the first full check that passes.

## Reproduction

1. Follow the [compact study](dcfr-compact-2026-12-27.md#reproducing-the-study)
   for the build, ranges, production worker harness and UI settings. Use
   the three widths above, in order, with navigation enabled and a 600 s
   measurement limit per worker. The limit belongs to the harness.
2. For native replay use the parallel release `river` binary with
   `RAYON_NUM_THREADS=9`, `trainingSchedule` set to
   `wide-flop-accelerated`, the same game and options, and the reported
   iteration count. Compare the entire returned snapshot.
3. Run `node --test scripts/postflop/dcfr-accelerated.test.mjs` to check
   the recorded games, targets, timings, native comparisons and keys.
