# Five river outcomes in one DCFR training pass

The five-second goal remains open. The combined traversal reproduces the
original strategy and both exact best responses for 128 and 256 hands per
player. The [measurement file](../../data/postflop/dcfr-five-outcomes-2026-12-25.json)
includes the production runs, qualification results and WASM fingerprints.

## Production browser results

Each solve started a new worker in isolated headless Chrome 159 on a
ten-core Apple M5 with 16 GiB. The Ac Jd 7h flop has 100 BB stacks behind
a 2 BB pot. Each street allows a 1 BB bet or an all-in with no raises.
Each player has the listed number of weighted private combinations.
The time includes setup, training, exact verification and delivery of the
first usable view. No two workers trained concurrently.

| Hands each | Build | Worker times (s) | Mean (s) | Training (s) | Checks (s) | Updates | NashConv / pot |
| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: |
| 128 | Previous | 10.097, 10.620, 10.193, 10.372 | 10.321 | 9.708 | 0.416 | 196 | 0.49493% |
| 128 | Fused | 10.550, 10.206, 10.543, 9.847 | 10.287 | 9.607 | 0.485 | 196 | 0.49493% |
| 256 | Previous | 21.160, 21.238 | 21.199 | 19.982 | 0.806 | 192 | 0.47872% |
| 256 | Fused | 21.096, 21.508 | 21.302 | 19.952 | 0.928 | 192 | 0.47872% |

These are back-to-back runs after the release build. Two baseline
runs before the experiments took 6.477 and 6.499 seconds for 128 hands.
The substantial variation with session conditions makes small differences
in the means unreliable. No production trial met the five-second target.

With a 60-second pause before each fresh 128-hand solve, the fused
build took 5.842 seconds and the previous build took 5.714 seconds. These
two additional observations are separate from the back-to-back means.

The development form returned the same 128-hand strategy in 10.57 seconds.
The keyboard submission, Check and Undo actions were exercised separately
from the production trials.

## Equal-work timing

Each pair alternated the two modules in blocks of eight updates with a
final block of four at 196. The timer covers only training. Independent
full checks after each pair produced identical snapshots. There are two
pairs with reversed starting order for 128 hands and one pair for 256.

| Hands each | Previous training (s) | Fused training (s) | Time change | Faster fused blocks |
| ---: | --- | --- | ---: | ---: |
| 128 | 10.562, 11.670 | 10.269, 11.493 | -2.11% | 28/50 |
| 256 | 25.423 | 24.228 | -4.70% | 13/24 |

## What changed

When both players check the river, the hand goes to showdown. Each of the two
bet sizes can also reach showdown from either player. During an
alternating DCFR walk, those five outcomes have different opposing
ranges but the same public board, hand ordering and card blockers.

Previously, the check/check path evaluated the hand index first. A
second call then evaluated four wagers in SIMD lanes. The
[training kernel](../../postflop-core/src/river/kernel/indexed/batch.rs)
now reads the blocker addition plan once, computes both rank prefixes
together and visits each valid output row once. The f64 check mass is
available when the two fold payoffs need it. The wager lanes keep their
previous f32 rounding. Reusing both existing scratch arrays keeps the
working-memory projection and the training schedule identity unchanged.

This saves index work. The solver still has to add five different reach
weights, calculate their payoffs and update each policy. A single pass
does not eliminate the floating-point work for an outcome. If the check
reach is empty, only the four wagers need evaluation. The original
single-opponent and zero-payoff paths handle their special cases before
the combined sweep. The evaluator still uses direct f64 summation near
blocker cancellation. The final policy and both best responses use f64.

The fast path requires a compiled index, between 64 and the selected
schedule’s maximum number of hands for each player, and exactly two wagers with fold or
call responses at both river openings. Other games retain their previous
paths. All results below apply to this betting tree.

## Distance to five seconds

The fastest fused 128-hand solve spent 5.306 seconds
training and 0.536 seconds on everything else. Even in that run, the
same 196 updates would have to fall from 27.07 to 22.78 ms apiece,
about 16% less training time. The back-to-back mean needs a much
larger reduction. Stopping after 128 updates gives 0.01975 BB of
NashConv, almost twice the 0.01 BB limit.

Reducing the number of updates required to qualify would cut work on
all three streets. A useful gate for another training schedule is the
full f64 gap at update 164. At that measured rate,
164 is the last whole update that fits the remaining training budget.
This diagnostic cannot qualify a policy without both best responses.

## Experiments left out of the release

- Storing the four f32 reaches and the f64 reach together in a 24-byte
  slot saved 0.11% of training time over 196 updates. It required extra
  per-thread scratch space.
- Packing five scaled integer reaches into one 128-bit vector reduced
  training time by 7.98% in a fixed-work comparison. The resulting
  strategy missed the threshold at 196 updates with 0.010213 BB of
  NashConv (0.511% of the 2 BB pot).
- Four early training trials alternated two groups of river cards,
  refreshing one group and blending it with the prior value of the
  other. None passed the full check by 212 updates. The recorded
  parameters are the first and last alternating updates, periodic full
  refresh interval (zero disables it), prior contribution in percent,
  whether to scale that contribution by the change in opposing mass,
  and whether to shift the group by betting history.
- A prototype omitted per-row bounds checks after validating every output
  width. The release keeps safe indexing. The common length checks before
  the row loop let the compiler share the index check across outputs.

## Reproduction

Use the 128- and 256-hand fixtures from the [previous training study](dcfr-training-cost-2026-12-23.md).
Build from baseline commit `526b3ec50` and from this revision with
`npm run build:postflop-core:threaded`. For the app run `npm run build`.
Serve its production chunks on two isolated loopback origins, substituting
the baseline scalar and threaded WASM binaries on one. The generated JS
bindings are identical. Use [the browser benchmark](../../scripts/postflop/browser-benchmark.js)
with one foreground worker at a time, navigation enabled, and a 1 GiB
budget at 128 hands or 2 GiB at 256. The order in the data file is the
run order within each width. Use the [paired timing worker](../../scripts/postflop/dcfr-training-pair.mjs)
as described in the previous study for the fixed-work comparisons.

Run the complete 128-hand native replay with the following command.
It compares every snapshot field to the archived production strategy,
accounting for the requested lane count in the memory projection.

```sh
cargo test --release --locked --manifest-path postflop-core/Cargo.toml \
  --features parallel,allocation-tracking --test batched_flop -- --ignored
```

Use `node --test scripts/postflop/dcfr-five-outcomes.test.mjs` to verify
the recorded comparisons.
