# Learned action prior with DCFR refinement

Solver and Live Practice choose the training schedule automatically.
For eligible expanded flop charts with at most half a pot left and up to
256 holdings on each side, the worker tries the fitted starting policy.
Other spots use their established schedules. If memory is tight the
worker can use a smaller layout for the same game. Preview and solve
use the same selection rules.

## When to replace a schedule

Benchmark candidates against the current automatic choice on the same
weighted ranges, betting tree and quality target. Include setup, DCFR,
both best responses and the first view in the browser WASM timing.
Ship a model only for spots where it reliably reduces time to a qualified
strategy. Discard slower candidates and keep model selection out of
Solver and Live Practice.

## What is learned

The 967,684-byte LP01 table estimates action probabilities from six
independently solved chart games. It indexes street, actor and betting
history, price, effective stack relative to pot, exact equity against the
weighted opposing range, and strength percentile. Each cell holds twelve
8-bit scores for fold, call, check, eight wager sizes and shove. Training
weights each compatible row by both players' reach and chance probability,
with a 0.0001 contribution from its original compatible mass so unlikely
lines still contribute. Fitting smooths neighboring strength and size bins
and uses pooled stack information and a heuristic fallback for sparse rows.

Inference projects the scores onto the actual legal actions, splitting
a class across actions of that class and mixing in 2% uniform probability.
This applies only to legal actions. It never changes the input hand weights
or adds missing hands. Each live holding retains separate regrets and an
independent average on every board. Initial positive regret mass uses 0.4
times the starting pot, scaled by public chance and compatible opponent
mass (with a 0.05 scale floor). The initial average has weight 64 times
the player's own realization reach with blocked hands masked. Both
contributions are discounted from the first update. No table lookup is
needed in subsequent DCFR iterations or the final best-response traversal.

Only the frozen profile's two full double-precision best responses can
qualify it. The sum of unilateral gains must be at most 0.005 of the starting
pot for the standard study. That guarantee covers the configured expanded
betting tree. It does not bound deviations to other legal sizes outside
the menu. Full range means every compatible positive-weight combination in
the selected preflop charts, with all future runouts.

## Reproduce the fitted artifact

From the repository root, with the pinned toolchains and packages installed,
run the following. The fitter always starts from the original DCFR schedules,
rejects learned teachers and rejects a teacher that misses its quality gate.

```sh
node scripts/postflop/learned-teachers.mjs > /tmp/teachers.json
RAYON_NUM_THREADS=9 CARGO_PROFILE_RELEASE_LTO=off CARGO_PROFILE_RELEASE_CODEGEN_UNITS=12 \
  cargo run --release --locked --manifest-path postflop-core/Cargo.toml \
    --features parallel,fit-policy --example fit_policy -- \
    /tmp/learned.bin /tmp/learned.state < /tmp/teachers.json
cmp /tmp/learned.bin postflop-core/src/river/initialize/learned-policy-v1.bin
cargo test --release --locked --manifest-path postflop-core/Cargo.toml \
  --features parallel,fit-policy --lib --test expanded_full_range
```

The optional third path after the model and state output paths loads a
previous lossless fitting state. Pass only the remaining teachers on stdin.
The state is local to offline fitting. Both WASM packages include the same
model, whose SHA-256 is
`5cf87d60ecaab8db645fbfd87650939207d6389a33c0f3f6b6f54b7e578a7178`.
Changing weights changes learned strategy identities. Keep v1 weights for
v1 replay and introduce a separate version for future weights.

| Depth and line | Flop | Updates | Teacher NashConv (% pot) | Compatible decision rows |
| --- | --- | ---: | ---: | ---: |
| 100 BB five-bet | Ts 9s 8s | 48 | 0.075184 | 4,732,749 |
| 100 BB four-bet | Kd 8s 3s | 104 | 0.495177 | 30,961,092 |
| 200 BB five-bet | Qh Qd 4c | 112 | 0.112080 | 20,158,468 |
| 200 BB four-bet | 6h 5c 2h | 120 | 0.496094 | 37,764,336 |
| 100 BB three-bet | Tc 9d 4d | 128 | 0.355298 | 98,919,648 |
| 100 BB single raise | Kc 9h 5c | 128 | 0.359573 | 262,362,564 |

The 454,898,857 observations include related decisions on the same trees.
The fitting flops exclude A, J, 7 and unpaired rainbow textures. The Ac Jd 7h
benchmark was used to tune prior strength and checkpoints. It measures
performance on that board and cannot establish generalization to other boards.

## Browser benchmark

Regenerate both WASM packages, run `npm run build` and serve the local
production build. Generate the two scripts below and run them one at a
time on the cross-origin isolated production origin in a visible foreground
tab in headless Chrome. Each invocation sets `globalThis.expandedSpeedReport`.
Wait for `pending` to be false and save the JSON before running the next
script. Use a fresh solver worker per row, excluding app compilation,
model fitting and competing benchmarks from the timing.

```sh
node scripts/postflop/expanded-speed-input.mjs --learned \
  100-fiveBet 100-fourBet 100-threeBet 100-single \
  200-fiveBet 200-fourBet 200-threeBet 200-single > /tmp/learned.js
node scripts/postflop/expanded-speed-input.mjs --learned --repeats 3 \
  100-fiveBet 100-fourBet 200-fiveBet > /tmp/learned-narrow.js
```

The benchmark rejects a different algorithm or game, an unqualified
strategy, a hidden tab, an incomplete root or incorrect after-check view.
The archived tests rebuild the weighted inputs and inspect the replay
schedule, memory preflight, profile values, unilateral gains and posterior
ranges. Exact chip and combo identities are shared with earlier runs.
Comparisons with prior timings are historical, not an interleaved A/B
experiment. Worker startup, full solve and first root view are timed
together. Navigation is a separate request for the next decision after
a check.

### Results on Ac Jd 7h

On a 10-core Apple M5 with 16 GB, Chrome 159 ran the production threaded
WASM in an isolated headless profile. Each row below is one fresh worker
from the [eight-game series](../../data/postflop/expanded-learned-2026-12-31.json.gz).
The existing worker's historical measurements are in the
[active series](../../data/postflop/expanded-active-2026-12-31.json.gz),
[short-game repeats](../../data/postflop/expanded-active-narrow-2026-12-31.json.gz)
and [earlier speed series](../../data/postflop/expanded-speed-2026-12-31.json.gz).
The 100 BB four-bet and 200 BB five-bet controls below use their three-run
medians. Other controls use individual measurements.

| Depth and line | OOP / IP | Earlier (s) | Learned (s) | Updates | DCFR (s) | Checks (s) | NashConv (% pot) |
|---|---:|---:|---:|---:|---:|---:|---:|
| 100 BB five-bet | 130 / 18 | 0.75 | 0.58 | 24 | 0.34 | 0.06 | 0.3511 |
| 100 BB four-bet | 144 / 141 | 8.75 | 9.03 | 92 | 8.50 | 0.25 | 0.4693 |
| 100 BB three-bet | 324 / 320 | 41.80 | 41.70 | 120 | 40.02 | 1.01 | 0.4813 |
| 100 BB single raise | 621 / 948 | 77.56 | 101.07 | 124 | 95.49 | 4.05 | 0.4794 |
| 200 BB five-bet | 95 / 120 | 7.80 | 8.83 | 104 | 8.30 | 0.20 | 0.4705 |
| 200 BB four-bet | 131 / 156 | 21.04 | 19.30 | 108 | 18.32 | 0.58 | 0.4806 |
| 200 BB three-bet | 284 / 354 | 63.75 | 72.50 | 144 | 70.27 | 1.36 | 0.4788 |
| 200 BB single raise | 778 / 993 | 153.50 | 233.13 | 232 | 225.93 | 5.00 | 0.4542 |

In [three subsequent trials](../../data/postflop/expanded-learned-narrow-2026-12-31.json.gz)
the same game produced an identical strategy key every time. The 100 BB
five-bet game took 0.50–0.74 s (median 0.69), the 100 BB four-bet game took
10.72–11.29 s (median 11.02), and the 200 BB five-bet game took 9.22–9.71 s
(median 9.61). Only the two five-bet games were consistently below 10 s.
The first series' after-check navigation took 0.2–2.9 ms.

A native checkpoint comparison at 24 updates on the 100 BB five-bet game
gave 0.6495% for cycle and 0.3511% for learned. Cycle passed at 28 updates
when checked every four updates. Its historical browser worker checked at
32. The reduced update count supports using the prior automatically on
short shove trees. Elsewhere the measured gains were inconsistent, and
both single-raised games took more updates. The older defaults remain
available through normal dispatch.

### Limit on the broad games

In the 100 BB single-raised game, 658,058,997 combo-action cells required
an average of 0.77 s per training update. Subtracting setup and both checks
from a 10 s budget leaves time for about six such updates. In a native
diagnostic the fitted initial profile had 140.29% NashConv on this game
and was still at 54.60% after 12 updates. A large stack allows mistakes
much larger than the starting pot. The coefficients learned here are
too coarse to infer close-to-equilibrium strategies on those lines.

Future work should first measure the gap before refinement and after a
fixed small number of updates on several new boards. A richer policy
can condition downstream actions on how the preceding actions changed
both ranges. Test whether it reduces errors on high-value raise and
shove lines enough to offset the extra inference pass. Keep the
independent best-response check and report setup and audit times separately.
