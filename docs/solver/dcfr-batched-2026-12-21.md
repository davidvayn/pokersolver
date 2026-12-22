# Batching river showdowns and compressing frozen strategies

**All seven 128-combo solves took more than five seconds.** On Ac Jd 7h, median
worker time was 7.53 s, of which 6.93 s was training. The two batched
solves bracketing the control averaged 7.77 s versus 10.76 s
for the previous schedule, a 27.8% reduction in this comparison.
The batched strategy qualified in the original game at 0.49493% NashConv. The control reached
0.47348%. These results apply to this game and machine.

## Browser measurements

[Raw measurements and identities](../../data/postflop/dcfr-batched-2026-12-21.json)
include the native replays, timing phases, memory use and compression
results. Times are seconds. Training and qualification columns are medians.

| Hands per seat and flop | Fresh workers | Training | Qualification | Updates | NashConv / pot |
| --- | ---: | ---: | ---: | ---: | ---: |
| 128 Ac Jd 7h, batched | 7.67, 7.86 | 7.12 | 0.44 | 196 | 0.49493% |
| 128 Ac Jd 7h, previous dense | 10.66, 10.87 | 9.44 | 1.14 | 208 | 0.47348% |
| 128 Ac Jd 7h, batched after idle | 7.10, 7.36, 7.53 | 6.66 | 0.39 | 196 | 0.49493% |
| 128 Jd Jh 3c | 6.77 | 6.15 | 0.43 | 180 | 0.46624% |
| 128 Kc Jc 7c | 7.49 | 6.82 | 0.44 | 188 | 0.46481% |
| 64 Ac Jd 7h | 4.73 | 4.25 | 0.32 | 212 | 0.48675% |
| 64 Jd Jh 3c | 4.81 | 4.40 | 0.26 | 216 | 0.41291% |
| 64 Kc Jc 7c | 5.03 | 4.62 | 0.28 | 216 | 0.46748% |

The first four runs were batched, dense, dense, batched. The separate
three-run series started after a 95-second idle interval. Each result came
from a fresh foreground worker on a 10-core, 16 GiB Apple M5, in isolated
headless Chrome 159 using ten compute lanes. No benchmarks or builds ran
concurrently during timing. Hardware load outside the test was uncontrolled.
These are small samples. The clock covers worker startup through first
usable response, with potentially cached assets. No solution was reused.
Each of the five Ac Jd 7h solves at 128 combinations was followed by two
Check reads. The longest measured 0.37 ms.
A separate keyboard submission took 8.81 s to a usable UI frame.
Desktop Check and mobile Undo both worked. The development server
returned a 404 for the favicon. No solver exception was reported.

A second experiment alternated the [previous](dcfr-extended-2026-12-21.md)
and current threaded WASM binaries on the same weighted ranges in
eight-update blocks, reversing order
after each block. Only one session trained at a time. Over 208 updates,
training alone fell from 12.29 to 10.07 s (18.1% less). The new
binary won 25 of 26 blocks. Both sessions checked after 128 and
208 updates. At 208, the batched policy reached 0.45107%.
Startup, checks and rendering are excluded from this experiment.

The new schedule qualified at 196 updates. Relative to 208, this saves
up to 508,032 river visits. At the median measured rate, a five-second
worker budget allows roughly 125 updates if other costs hold
steady. The measured gap after 128 updates was 0.01975 BB, nearly
twice the limit. Reaching five seconds at 196 updates would require
cutting another 36% from training time.

An earlier development build with the same 128-combo browser strategy ran
in 10.65 and 10.90 s. Its two controls took 14.53 and 14.38 s. The native
replay mismatch described below prompted a rebuild. Use the final measurements
above for the comparison. Absolute latency varied across laptop sessions.

## Where the time went

The test is the weighted Ac Jd 7h flop with 128 private combinations per
player, a 2 BB pot, 100 BB behind, a 1 BB bet and a shove at every street,
and no raises. All cards, combinations and legal actions stay in the game.
The two best-response gains must sum to at most 0.01 BB. This says nothing
about deviations to sizes outside the configured tree.

There are 49 possible turn cards and 48 subsequent river cards before
private blockers. Each of the first two streets can continue by check/check,
bet/call or check/bet/call. That makes 21,168 river betting subtrees, each
with distinct strategies. Every DCFR update walks them once per seat unless
both reaches vanish. A saved update avoids up to 42,336 river visits.
A check and a bet/call can produce different strategies on the same board,
so the solver keeps their histories separate.

### Experiments

- Sampling one river per group of four for updates 5–84, then returning to
  complete updates, still missed at update 260. With the equivalent of 200 complete river
  passes per player the gap was 0.01130 BB. Correcting sampled changes with
  a running estimate of the other river payoffs reached 0.01314 BB. Neither
  variant is served. The stopping test covered every public card.
- Starting with river regrets based on rank percentiles, equity and pot
  odds missed at update 200 with 0.02542 BB. Limiting reductions of positive
  regrets also missed at 192 updates. The new schedule starts with zero
  regrets and keeps the original dense discounts.
- The selected training kernel packs four distinct showdown reaches into
  one blocker and rank sweep. Both opposing wager sizes and both responses
  to our wagers share the same sorted hands. Check/check uses the existing
  f64 sweep. Fold mass follows by subtracting called mass from compatible
  parent mass. Near cancellation the kernel sums live, compatible hands
  directly in f64. The f32 training estimate can still have substantial
  relative error for very small residuals after blocker subtraction. Only
  the independent f64 passes can qualify a strategy.
- A call facing a smaller bet now receives 1/2 regret weight. Large calls
  retain 1/8. The change only affects training. The [contract](postflop-core-contract.md#m4-joint-flopturnriver-extension)
  specifies the exact cutoff, schedule, checkpoints and strategy identity.
  Every reported strategy was frozen and checked using two full f64 best
  responses. Legacy schedules retain their original identities.

### Could we freeze the flop and turn early?

A separate native experiment repeated the two response calculations with
a restriction. At each decision on a frozen street, the responding player
must take the average strategy's probability-weighted expectation of child
responses. On other streets they can maximize. The opponent stays fixed
throughout. All three columns are the sum of both players' gains in BB.
They are separate best responses and cannot be added.

| Updates | Flop and turn deviations only | River deviations only | Unrestricted |
| ---: | ---: | ---: | ---: |
| 48 | 0.048672 | 0.049444 | 0.123696 |
| 80 | 0.016293 | 0.019560 | 0.043167 |
| 128 | 0.006994 | 0.009222 | 0.019747 |
| 196 | 0.003297 | 0.004646 | 0.009899 |

At update 80, either restriction alone still allows gains above 0.01 BB.
This rules out serving that checkpoint. It also argues against treating
flop and turn as converged while refining just the river. A useful next
experiment would train the earlier streets more frequently between complete
river updates, then recompute the exact best responses on the entire tree.
The diagnostic changes no production code.

## Replay and memory

Native release replays matched the entire returned snapshot for each
of the six batched games. Scalar parity tests cover 64 by 65 and 128 by
128 on a shorter tree. A prototype used native pointer sizes to decide
whether a board's blocker index fit. Seven board and seat combinations
crossed that boundary on this fixture, changing training arithmetic. The
fixed portable allowance costs 75,264 bytes in the plan. Older schedules
retain their original dispatch.

The 128-hand plan projects 844,376,638 bytes. Peak tracked
allocation was 674,602,317 bytes and maximum WASM memory was
680,067,072 bytes. The 1 GiB budget fits. A budget of
843,812,062 bytes selected the old ten-lane dense plan and reproduced the
old snapshot exactly. At 512 MiB the worker refused the game without
dropping hands, actions or runouts.

## Strategy storage experiment

The current browser still trains and serves f64 averages. The
[codec experiment](../../postflop-core/src/river/codec.rs) simulates
freezing those averages into smaller formats, decodes them into the
retired regret allocation and checks both full best responses again.
The bytes below are projected average-table payloads for the 196-update
policy. They exclude table offsets, scratch, other solver data and
conversion peaks. The original f64 average occupies 305,586,176 bytes.
Row error is the largest sum of absolute action-probability changes on
any originally positive row.

| Encoding | Projected bytes | Lost positive rows | Lost positive actions | Max row error | Decoded NashConv / pot |
| --- | ---: | ---: | ---: | ---: | ---: |
| cell-f32 | 152,793,088 | 0 | 0 | 5.718e-08 | 0.494929% |
| node-u16 | 76,908,128 | 2,883,309 | 9,935,626 | 1.333 | 0.494569% |
| row-max-u16-frozen | 76,396,544 | 0 | 8,813,503 | 3.05e-05 | 0.494672% |
| simplex-omit-last-u16-frozen | 45,701,504 | 0 | 8,856,163 | 3.051e-05 | 0.494679% |
| simplex-omit-last-u8-frozen | 23,873,920 | 0 | 12,514,971 | 0.007842 | 0.491683% |
| conditional-sqrt-u16-frozen | 45,701,504 | 0 | 0 | 3.421e-05 | 0.494927% |

**Prefer the conditional 16-bit prototype for further testing.** For
each action except the last, split the remaining probability between that
action and its successors. Store which share is larger in one bit. Use
15 bits for the square root of twice the smaller share, reserving zero
for exact zero. The last action gets the residual. One bit per row,
rounded up per node, distinguishes zero accumulated mass from a pure
last action and preserves the exact uniform fallback. This costs
45,701,504 bytes including 2,046,336 bitmap bytes, a reduction of 85.04%.
The older 208-update policy also qualified at
0.473476% after decoding. Neither lost positive actions. The smallest
positive share per split is about 4.66e-10. Very rare action frequencies
can therefore change by a large relative amount.

One scale per node erased entire positive rows. In a separate experimental
WASM build of the older solve, deriving missing mass from a predecessor
action with 32-row block scales erased 2,568,890 live rows and produced a
worst row error near 2. A passing aggregate NashConv alone would hide
that failure. The auxiliary WASM encoding probes in the data file were
exploratory. The native comparison above is reproducible in this tree.

For 1,176 uniformly weighted legal combos per player, the same game
projects 350,946,624 cells and 5,944,033,600 bytes on ten lanes. A
frozen conditional table alone would occupy about 420 MB. Training still
requires both accumulated masses and signed regrets. At two bytes per
cell in each table plus a four-byte scale per decision per table, the
arithmetic projection is 1,733,697,280 bytes. This is an untested memory
estimate. Quantizing every update may change convergence. A production
implementation should first stream frozen decoding into bounded scratch,
hash and certify the decoded strategy, then test training quantization
separately on weighted and skewed ranges with measured allocator peaks.

## Reproduction

Use the [weighted fixtures](../../data/postflop/dcfr-wide-2026-12-19.json)
and the additional paired and monotone fixtures in the raw measurements. Run
`npm run build:postflop-core:threaded` and `npm run dev`, load
`/solver` in a dedicated browser with cross-origin isolation, and execute the
[worker harness](../../scripts/postflop/browser-benchmark.js) with
`targetPotFraction: 0.005`, navigation enabled, and 1 GiB for 128 hands
or 512 MiB for 64. The comparison binary is from `614f6ea37`. Replay
the two native storage probes serially from the repository root.

```sh
RAYON_NUM_THREADS=9 cargo test --release --manifest-path postflop-core/Cargo.toml \
  --features parallel --lib river::codec:: -- --ignored --test-threads=1 --nocapture
node --test scripts/postflop/dcfr-batched.test.mjs
```
