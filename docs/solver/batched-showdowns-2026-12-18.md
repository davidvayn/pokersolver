# Batched terminal evaluation and weighted flop training

The 32-hand Ac Jd 7h benchmark reached **9.63 seconds median** in six fresh
Chrome workers. Four runs finished under ten seconds. The slowest took 10.77
seconds. No run finished under five. The two form-to-result checks took
10.54 and 7.58 seconds and returned the same strategy key.

[Inputs and raw results](../../data/postflop/batched-showdowns-2026-12-18.json)
include the four games, worker phases, quality values, navigation and native
kernel samples. One hand means one exact private two-card combination per
player. All flops used a 2 BB pot, 100 BB behind each, one 1 BB opening size
and an all-in, zero raises, every compatible turn and river, and a 512 MiB
working budget. The 32-hand benchmark retains 9,549,568 combo-action cells.
The Standard limit was 0.01 BB NashConv (0.5% of starting pot). The bound
covers the configured game. It says nothing about additional bet sizes.

| Flop | Hands per player | Training | Updates | Median seconds | Runs | NashConv / pot |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| Ac Jd 7h | 32 | Previous build, classic | 608 | 21.04 | 3 | 0.4840% |
| Ac Jd 7h | 32 | Weighted | 320 | 9.63 | 6 | 0.4875% |
| Jd Jh 3c | 32 | Weighted | 320 | 9.31 | 1 | 0.3620% |
| Kc Jc 7c | 32 | Weighted | 320 | 9.23 | 1 | 0.4011% |
| Ac Jd 7h | 16 | Current build, classic | 608 | 14.96 | 2 | 0.4713% |
| Ac Jd 7h | 16 | Weighted | 352 | 8.21 | 2 | 0.4931% |

All four weighted browser snapshots matched the parallel native replay,
including the full strategy fingerprint and quality values. The same
binary with classic training reproduced the earlier 32-hand snapshot
and the 16-hand control. On the paired and monotone flops classic training
first qualified at 480 and 416 updates respectively, checking at multiples
of 32. The raw file records the native NashConv in BB at each sampled step.

## What changed

- Indexed boards reuse the compiled blocker sums for folds. Once the board
  mask has removed blocked hands, a single ordered total serves both
  cancellation thresholds. Nonzero blocked inputs still take separate totals.
  Near cancellation the kernel sums compatible hands directly.
- Training batches final fold/call decisions and all-in runouts. A final
  decision can share the same mass vector for both prices, or split opposing
  reach once and add the two prices. All-in branches without decisions apply
  the turn and river chance divisors once per opposing hand, then mask and
  accumulate in the original card order. Three-action normalization uses
  two-hand SIMD on threaded WASM.
- The [weighted schedule](postflop-core-contract.md#m4-joint-flopturnriver-extension)
  changes regret updates and averaging. The browser selects it on flops with
  at least 16 positive board-legal combos per side, all-ins enabled and both
  remaining stacks at least ten times the current pot. At five million or
  more projected cells it checks every 64 updates. Smaller layouts keep the
  existing early checks. A result requires the same two exact best responses,
  probability checks and chip conservation as classic DCFR.

The largest gain came from fewer iterations and fewer full checks. On the
32-hand benchmark the earlier 384-update experiment took 13.31 seconds in
one vectorized run. Separating the response discount and lowering the
relative call update weight brought qualification down to 320. These
parameters were tuned on this benchmark. The two other boards use different
ranges and are single checks of generalization. They do not establish a
latency or convergence guarantee for arbitrary games.

## Measurement and replay

The browser was isolated headless Chrome 159 on an Apple M5 with ten logical
cores and 16 GiB RAM. Each run used a fresh ten-lane worker, a foreground
page and the threaded WASM bundle from the local development server. Timings
include worker startup through qualified result delivery. Two groups of three
weighted runs used the same 32-hand computation and produced identical
snapshots. The second group followed extending eligibility to 16 hands.
The groups had medians of 10.45 and 9.05 seconds. Background load varied.
The previous build was `bf9d26b4a`. The observed 54% reduction combines
kernel, schedule, checkpoint and machine-load effects.

For the weighted 32-hand rainbow game the peak tracked allocation was
190,558,232 bytes. The first Check view and the repeat each took at most
0.33 ms in the worker harness, excluding rendering. Separate form tests used
keyboard submission, checked the returned identifiers, and exercised Check
and Undo at desktop and mobile widths. Scalar WASM also qualified all five
[river regression cases](terminal-payoffs-2026-12-18.md#browser-check).

Run the [Chrome harness](dense-flop-2026-12-17.md#reproduction) with each
recorded fixture, targetPotFraction 0.005, memoryBudgetBytes 536870912,
navigation enabled, and one worker at a time. For native replay, build
`postflop-core` in release mode with `allocation-tracking,parallel` and run
`river` with `RAYON_NUM_THREADS=9` to match the ten-lane layout. Feed JSON
with `game` from the fixtures, `iterations` from the snapshot, and the matching
`trainingSchedule` of `wide-flop` or `classic`. The latter is the default
for a direct session. Strategy keys distinguish the algorithms.

For the [native terminal microbenchmark](terminal-payoffs-2026-12-18.md#reproduction)
the order was old, new, new, old, old, new. Median time in ns per all-hand
call at 32 hands moved from 161 to 159 for dense showdowns and 96 to 89 for
folds. At 64 hands dense showdowns moved from 324 to 316 and folds from
229 to 147. Sparse 64-hand timings rose from 313 to 322. Small changes
are within the observed variation. The samples do not support a large
standalone speedup for dense showdowns.
