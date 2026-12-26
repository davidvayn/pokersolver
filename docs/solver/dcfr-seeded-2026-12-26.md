# Starting wide-flop DCFR from showdown equity

On the 128-hand test flop, the seeded solver reached Standard quality in
136 iterations. The previous release took 196. Both production workers
checked the full game, including all legal turn and river cards.

The [measurements](../../data/postflop/dcfr-seeded-2026-12-26.json)
include the strategy keys, both best responses, individual times and
memory use. This is a comparison of a specific betting tree on one laptop.

## Production worker results

Each player has 128 or 256 weighted combinations on Ac Jd 7h, with
100 BB behind a 2 BB pot. Each street permits a 1 BB bet and an all-in
with no raises. Runs used a ten-core Apple M5 with 16 GiB and an isolated
foreground Chrome 159 tab. Each worker used ten compute lanes.

| Hands each | Version | Updates | NashConv / pot | Rested (s) | Back-to-back (s) | Back-to-back mean (s) |
| ---: | --- | ---: | ---: | ---: | --- | ---: |
| 128 | Baseline | 196 | 0.4949% | 5.641 | 5.833, 6.311 | 6.072 |
| 128 | Seeded | 136 | 0.4761% | 4.338 | 4.180, 4.326 | 4.253 |
| 256 | Baseline | 192 | 0.4787% | — | 13.358, 13.682 | 13.520 |
| 256 | Seeded | 136 | 0.4614% | — | 9.186, 10.081 | 9.634 |

Each rested trial followed a 70-second pause, seeded first. The subsequent
128-hand runs used baseline, seeded, seeded, baseline order. The 256-hand
runs used the reverse order. Runs were serial. These small samples are
sensitive to laptop load. The rested observation and consecutive trials
are reported separately.

Mean back-to-back latency fell by **30.0% for 128 hands** and
**28.7% for 256 hands**. All three seeded 128-hand trials were below
five seconds. One of two 256-hand trials exceeded ten seconds. The
128-hand worker spent 3.794 seconds training on average in the two
consecutive trials, down from 5.599. The initial preparation cost rose
from 143 to 170 ms. At 256 hands, training fell from 12.534 to 8.687
seconds and preparation grew from 273 to 327 ms.

The temporary strength arrays are dropped before allocating the
average strategy. The peak allocation tracked by Rust increased by
2,080 bytes for each fixture, and both memory projections stayed the
same. These measurements exclude browser process memory. Check and
repeat navigation took at most 0.53 ms in the new worker, excluding
rendering. Native replay matched both qualified snapshots exactly.

The development form was tested separately after a 70-second pause. It
delivered the same 128-hand strategy in 4.15 seconds from keyboard
submission, including 4.07 seconds in the worker.

## How the solver starts

A solver with zero regrets starts each decision by choosing uniformly
among its legal actions. On this flop that assigns the same opening
probability to checking, betting 1 BB and shoving 100 BB. The first
training updates spend time correcting the resulting bets and calls.

The [initializer](../../postflop-core/src/river/initialize.rs) uses the
showdown evaluator once per unordered river board for each player's
weighted starting range. It accumulates wins plus half of ties and
compatible opponent mass separately for the flop and both possible
turns. This accounts for private card blockers. It groups equal equities
when computing each hand's weighted percentile. Each legal action history
still gets independent regret and average rows.

The starting probabilities are heuristics. Ordinary bets favor stronger
hands and some weak hands as bluffs. Wagers over three times the pot
favor the extremes of the strength distribution. The initial calling
frequency depends on the amount to call relative to the pot. A 3% uniform
component gives every action positive initial weight at a reachable row.
The initial regret total is 0.18 times the current pot in BB, scaled by
the public card probability. The heuristic contributes no mass to the
average strategy.

DCFR then runs the same two player walks per iteration as the extended
batched solver. Every checkpoint evaluates the average strategy and
both players' best responses over the full game in f64. The worker
delivers a strategy only when the sum of deviation gains is at most
0.5% of the starting pot. Here the limit is **0.010 BB**. This measures
exploitability within the configured tree. It does not bound gains from
using other betting sizes or raises.

## Convergence experiments

The first screen tested three settings per approach on the 128-hand
rainbow flop. These are the lowest measured NashConv values at 164
iterations in each group. All used the same ranges and game.

| Training change | Best NashConv / pot |
| --- | ---: |
| Existing schedule | 0.6497% |
| Wager weights | 0.6600% |
| Time-varying discounts | 1.9451% |
| Average strategy weights | 0.6977% |
| Strength-based initialization | 0.3295% |
| Early strategy smoothing or seat order changes | 0.6920% |
| Street-specific negative discounts | 0.6437% |
| Regret clipping | 0.7039% |

After the initial screen, 20 more trials varied seed magnitude,
wager weights, defense frequency and the uniform component. The
measurement file records all 23 initialization trials. The six
parameters are initial regret magnitude, large overbet weight,
ordinary bet weight, defense multiplier, street mask (flop 1, turn 2,
river 4) and uniform share. The selected values are
`[0.18, 0.23, 1.15, 1, 7, 0.03]`. The 128-hand rainbow game was used
for tuning. The other games were checked separately.

The production implementation sums tied hands in canonical order for
reproducible results across platforms. The following independent browser
checks use that implementation. Times from this diagnostic sweep are
excluded from the production comparison. Entries show the first passing
checkpoint **among the sampled iterations** and the gap at 164.

| Board | Hands per side | Passing check | NashConv / pot at 164 |
| --- | ---: | ---: | ---: |
| Ac Jd 7h | 64 | 144 | 0.3960% |
| Ac Jd 7h | 128 | 136 | 0.3336% |
| Ac Jd 7h | 256 | 132 | 0.3251% |
| Jd Jh 3c | 128 | 128 | 0.1738% |
| Kc Jc 7c | 128 | 144 | 0.3419% |

These sample results do not guarantee convergence in 164 iterations
for arbitrary ranges or betting trees. The production worker first
checks at 112, then estimates when to check again from the measured gap.
It continues training after any miss. A different checkpoint sequence can
therefore qualify the same game later than the diagnostic sweep.

## Reproduction

1. Build commit `00ccbe1df` and this revision separately with
   `npm run build:postflop-core:threaded` and `npm run build`. Keep each
   revision's JavaScript chunks and WASM assets together. Serve
   `/_next/static/` on separate loopback origins with COOP and COEP.
2. Use `fixtures["128"]` from [the wide flop games](../../data/postflop/dcfr-wide-2026-12-19.json)
   and `fixture256` from [the extended games](../../data/postflop/dcfr-extended-2026-12-21.json).
   The two extra boards use `additionalFixtures.paired128run` and
   `additionalFixtures.mono128run` from [the batched games](../../data/postflop/dcfr-batched-2026-12-21.json).
3. In an isolated foreground Chrome tab run
   [the browser benchmark](../../scripts/postflop/browser-benchmark.js)
   against the emitted worker, one fixture at a time with navigation enabled.
   Set `targetPotFraction` to 0.005 and the memory budget to 1 GiB for
   128 hands or 2 GiB for 256. Measure each fresh worker through delivery
   of its first usable view. Exclude the two subsequent navigation calls.
4. Replay with the native `river` binary and nine Rayon pool threads plus
   the coordinator. Set `trainingSchedule` to `wide-flop-seeded` and
   use the production checkpoints from the measurement file. To replay
   the previous strategies select `wide-flop-batched` at 128 or
   `wide-flop-batched-extended` at 256 and use their original iteration counts.
5. Run `npm run test:postflop-core` for release tests, native and scalar WASM
   parity and independent best-response checks. Run
   `node --test scripts/postflop/dcfr-seeded.test.mjs` to validate the records.
   The full 128-hand replay of both schedules is available with
   `cargo test --release --locked --manifest-path postflop-core/Cargo.toml --features parallel,allocation-tracking --test batched_flop -- --ignored`.
