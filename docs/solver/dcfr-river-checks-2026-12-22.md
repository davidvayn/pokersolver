# Faster exact river checks

The 128-hand game took **7.09 seconds on average**, above the five-second
goal. The same-day baseline was 7.38 seconds. Full quality checks used
27.4% less time. The solver returned the same frozen strategy, profile
values and both best responses.

[Raw observations and solver identities](../../data/postflop/dcfr-river-checks-2026-12-22.json)
include the baseline and current WASM hashes. The comparison uses the
previous release at `30fd7e133`.

## Production browser measurements

Each run starts a fresh worker on an Apple M5 with 16 GiB, ten compute
lanes and isolated headless Chrome 159. Elapsed time starts at worker
creation and includes the first qualified strategy view. The two
versions ran one at a time in the order shown. Training and verification
times are arithmetic means in seconds. Verification includes intermediate
checks, both best responses and the final strategy fingerprint.

The flop is Ac Jd 7h. Each player has the listed number of weighted
combinations and 100 BB behind. The starting pot is 2 BB. The game
offers a 1 BB bet and an all-in per player on each street, with no
raises. Each solve keeps all legal cards and uses the 0.5% NashConv
limit for this betting tree. Memory budgets were 1 GiB at 128 and 2 GiB
at 256.

| Hands per seat | Version | Worker seconds | Mean | Training | Verification | Updates | NashConv / pot |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 128 | Previous | 7.227, 7.538 | 7.382 | 6.712 | 0.476 | 196 | 0.49493% |
| 128 | Current | 6.961, 7.212 | 7.087 | 6.563 | 0.345 | 196 | 0.49493% |
| 256 | Previous | 20.897, 24.697 | 22.797 | 21.301 | 1.151 | 192 | 0.47872% |
| 256 | Current | 16.783, 25.860 | 21.321 | 20.174 | 0.832 | 192 | 0.47872% |

The 128-hand order was previous, current, current, previous. The 256-hand
order was reversed. Mean worker time fell 4.0% at 128 and 6.5% at 256.
The 256-hand quality checks took 27.7% less time. Navigation requests on
the current build returned in under 1 ms on these paths.

These are two observations per version per width. Temperature and other
system activity varied. The second 256-hand comparison was slower overall
on the new build. Training code is unchanged, so the observed variation in
training time should not be credited to the new evaluator.

At 128, the current build spent 6.56 seconds training and 0.52 seconds
elsewhere. Reaching five seconds at this overhead would require about
32% less training time. Even eliminating verification entirely would
miss the target. At the same cost per update the solver could afford
about 133 updates. At 128 updates the full gap was still 0.01975 BB,
almost twice the limit.

## Repeated checks at identical updates

The two diagnostic sessions alternated eight-update batches in the
same browser. These timings were taken later under sustained load.
Each verification column is the mean of six full checks on the same
frozen policy. These checks include validation, both best responses and
the policy fingerprint. They are separate from the worker trials above.

| Hands | Updates | Previous training (s) | Current training (s) | Previous check (ms) | Current check (ms) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 128 | 200 | 13.394 | 13.793 | 402.82 | 261.60 |
| 256 | 192 | 23.660 | 23.277 | 656.24 | 466.88 |

The two packages returned identical final snapshots at each width.
They also reported identical NashConv at update 128. Both gaps exceeded
the limit (0.01975 and 0.01902 BB). With hashing enabled the current
evaluator finished first in all 12 pairs, saving 35.1% at 128 and 28.9%
at 256. The initial unsuccessful check skips the fingerprint and was
slower on the new package at 128. The 128-hand diagnostic ends at 200
to keep every batch the same size. The live worker stopped at 196.

## Development app and native replay

The development worker ran one fresh solve for each row. The 64-hand
game used a 512 MiB budget. The native release solver reproduced each
complete browser snapshot, including the strategy fingerprint.

| Hands | Flop | Worker seconds | Updates | NashConv / pot |
| ---: | --- | ---: | ---: | ---: |
| 64 | Ac Jd 7h | 5.962 | 212 | 0.48675% |
| 128 | Ac Jd 7h | 9.120 | 196 | 0.49493% |
| 256 | Ac Jd 7h | 21.564 | 192 | 0.47872% |
| 128 | Jd Jh 3c | 10.264 | 180 | 0.46624% |
| 128 | Kc Jc 7c | 10.413 | 188 | 0.46481% |

Submitting the 128-hand rainbow game by keyboard took 9.69 seconds
to the displayed result, including 9.58 seconds in the worker. The
strategy and game keys matched the production trials. The development
app also showed the checked branch and returned to the root after Undo
at a 390-pixel viewport.

## What changed

The solver reduces work when checking the frozen average and loading
strategy views. It still trains on every public card.

On this game, 49 turn cards, 48 river cards and three ways to continue
on each earlier street give 21,168 river betting subtrees. Each has four
terminal fold/call decisions. Across the two seat evaluations the new
path avoids up to 338,688 recursive calls to individual leaves per full
check (21,168 × 4 × 2 seats × 2 leaves). Zero-reach branches were already
skipped. The same showdowns are priced inside the paired calculation.

- For a player choosing whether to fold or call on the river, the same
  opponent hands are possible for both actions. Compute their weight once
  when pricing the showdown and reuse it for the fold. Preserve each
  action's value, take the policy-weighted sum for play and the higher
  value for a best response.
- When the opponent acts, apply each action's own probability before
  calculating its contribution. The indexed evaluator adds fold value
  directly to call value. Both paths retain f64 arithmetic.
- Workers take the next turn card or policy chunk as they finish. Each
  writes a distinct result. The caller adds the turn results in the
  existing order and hashes chunks in canonical order. The number of
  scratch buffers remains bounded by the lane count.

## What did not ship

The 128-hand trials used the same two best responses on all cards and
actions. The limit is 0.01 BB for a 2 BB pot. Values below are the sum of
both players' possible gains, measured in BB at update 196.

| Training experiment | NashConv (BB) |
| --- | ---: |
| Released training schedule | 0.009899 |
| Alternate complementary river samples early | 0.016961 |
| Sample lower-reach branches | 0.011565 |
| Optimistic flop and turn updates | 0.012964 |
| Both players use the same starting flop policy per update | 0.026654 |
| Calculate payoff relative to folding | 0.010249 |
| Delay river averaging for 80 updates | 0.010591 |
| Delay river averaging for 52 updates | 0.009984 |
| Lower precision throughout more of training | 0.010481 |

The shorter averaging delay passed at 196, with less than a 1% difference
in matched training time. Its larger gap at 128 could change the next
scheduled check. Lower precision passed at 204, but saved only 0.91%
on equal work over 208 updates. Skipping exactly empty reaches saved
less than 1% over 200 updates. None justified a new training implementation.
The raw data also records five opening regret seeds and seven late
discount rules. Seed parameters are relative all-in, regular bet, small
call and large call weights, followed by optional overall magnitude and
board-length limits. Discount parameters are the last unmodified update,
negative response discount and averaging exponent.

## Reproduction

Use the fixtures in the [raw data](../../data/postflop/dcfr-river-checks-2026-12-22.json)
and the [parallel training study](dcfr-parallel-2026-12-22.md). Build both
packages with `npm run build:postflop-core:threaded` and the app with
`npm run build`. Serve the emitted production worker and its supporting
chunks under `/_next/static/` on two isolated loopback origins. Keep the
JavaScript fixed. On one origin use the WASM assets from `30fd7e133` in
place of both current WASM files. The generated JavaScript bindings are
identical. Run `scripts/postflop/browser-benchmark.js` with one foreground
worker per solve, navigation enabled and a target pot fraction of 0.005.
Use the listed order, starting with the 128-hand games.

For the diagnostic, initialize the two threaded modules on separate URLs
in one dedicated worker, with nine pool threads per module. Create one
`RiverSession` per package with the same game, memory limit and schedule.
Use `wide-flop-batched` for 128 and `wide-flop-batched-extended` for 256.
Only one session runs at a time. Alternate the order every eight updates,
starting with the previous package for 128 and the current one for 256.
Call `checkpoint()` after 128 updates and at the end of each run. Finally
alternate the order of six pairs of `check()` calls and confirm the
strategy key on each call. Time each operation with `performance.now()`.

For native replay, build the release `river` binary with features
`parallel,allocation-tracking` and set `RAYON_NUM_THREADS=9`. Send the same
game, options and training schedule with the actual worker iteration count
and checkpoints at 128 and the last update. Compare every field of the
final snapshot. Run `node --test scripts/postflop/dcfr-river-checks.test.mjs`
to check the recorded evidence against the previous study.
