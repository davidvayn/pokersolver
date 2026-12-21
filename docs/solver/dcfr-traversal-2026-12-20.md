# DCFR traversal cost in browser WASM

All **30 consecutive 64-hand solves** in the final series finished in
under ten seconds. The median was **6.66 s**, the nearest-rank 90th
percentile was **7.20 s** and the maximum was **8.53 s**. This meets the
project's 30-run worker criterion on this fixture in that session. During
an earlier period of heavier laptop activity, all four runs of the same
build exceeded ten seconds. Latency remains sensitive to competing work.

[Raw timings, binary hashes and snapshots](../../data/postflop/dcfr-traversal-2026-12-20.json)
use [the same games](../../data/postflop/dcfr-wide-2026-12-19.json)
and [the same stopping rules](dcfr-sustained-2026-12-20.md) as commit
`9bb7a1cd0`. Each player has 100 BB behind a 2 BB pot on Ac Jd 7h.
The tree permits a 1 BB bet or an all-in on each street, with no raises.
The hand counts are live weighted private combinations per player.

## What changed

A native sampling profile put terminal payoffs first. The updated solver
reduces work within each walk of the existing game.

- A lane reuses 512 floating-point slots for blocker sums and 129 for sorted
  rank prefixes. The zero slots stay zero. Each board overwrites every
  other slot it reads. This consumes about 5 KiB of thread-local scratch
  per lane. No reach or strategy from another solve is used.
- At setup the indexed evaluator separates hands whose tie calculation
  always cancels to zero. Subtraction order matters. For example,
  `(x - y) - x + y` can leave a residual when `y` is tiny. Such rows
  still execute the original calculation.
- At the last fold/call decision the acting player can price folds directly
  from the showdown's compatible mass while updating regrets. The opponent's
  two terminal values can be combined during the fold pass. The river walk
  can also add the response directly into the parent.
- The threaded WASM worker processes two hands together for two- and
  three-action reach calculations. Each action shares the same per-hand
  denominator and zero-row mask. Each lane still divides directly.
  An unmatched last hand follows the single-row path.

No new schedule or strategy identifier is required. The checks compare
complete frozen snapshots with the previous release and with native Rust
for both widths, 32 hands and the paired and monotone 64-hand controls.
Scalar river controls cover 32 through 1,176 input hands.

## Training in isolation

To isolate traversal cost, a separate Chrome module worker loaded the two
unmodified threaded packages side by side from a loopback server. Each had
a separate session and nine pool workers plus the coordinator. In each
window, one session ran `step(8)` and then the other ran the same updates.
The previous build went first in the opening window, and the lead alternated
thereafter. Only one session trained at any time. Each session checked the
policy after 128 updates and at the final count. Timings cover the synchronous
`step` calls only. Both final snapshots matched the release fixtures exactly.

| Hands each | Previous per update | New per update | Reduction | Faster windows |
| --- | ---: | ---: | ---: | ---: |
| 64 | 27.82 ms | 24.21 ms | 13.0% | 27 of 27 |
| 128 | 98.54 ms | 91.18 ms | 7.5% | 24 of 26 |

Each update includes both players' walks. The per-update times above are
total training time divided by updates. Alternating short windows reduces
the influence of changing laptop load. Holding two sessions in memory and
running eight updates per call differ from normal app usage. The windows
come from one solve per build and width, so they are correlated.

## Fresh-worker results

| Group | Hands each | Runs | Median solve | Range | Median training per update | Under 10 s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Previous | 64 | 4 | 17.41 s | 14.44–19.65 s | 74.27 ms | 0 |
| New | 64 | 4 | 17.51 s | 12.75–18.45 s | 73.64 ms | 0 |
| Previous | 128 | 2 | 44.95 s | 44.92–44.98 s | 203.51 ms | 0 |
| New | 128 | 2 | 38.54 s | 32.59–44.50 s | 173.92 ms | 0 |
| New after idle | 64 | 12 | 5.70 s | 4.92–6.13 s | 23.44 ms | 12 |
| New sustained | 64 | 30 | 6.66 s | 6.53–8.53 s | 27.63 ms | 30 |
| New after sustained | 128 | 1 | 18.47 s | 18.47–18.47 s | 82.83 ms | 0 |

The first four rows compare complete solves under variable load. The
64-hand median changed by only 0.10 s and the 128-hand sample is small.
The later runs show what this laptop sustained as conditions changed.
They cannot establish a speedup relative to the earlier controls.

On the separate 64-hand UI check, keyboard submission to a usable result
took 13.49 seconds. The ten-second warning appeared. Check and Undo worked
at desktop and mobile widths. First and repeated Check requests in the
30-run series took at most 0.55 ms in the worker, excluding rendering.
The single 64-hand control solves on Jd Jh 3c and Kc Jc 7c took 12.07 s
and 14.79 s respectively. Both retained their original strategy keys.

## Quality and memory

Both players' full best responses are evaluated over all compatible cards
and future runouts at Standard. At 64 hands the solver returned the same
216-update policy with 0.009849 BB NashConv (0.4925% of pot). At 128 it
returned the same 208-update policy with 0.009470 BB (0.4735%). Both are
below the 0.01 BB limit for this tree. These values make no claim about
extra betting sizes.

The default 512 MiB budget fits 64 hands. The serial projection for 128
is 780,400,128 bytes, so the worker refused that budget. Timed 128-hand
trials used 1 GiB. The default budget and both ranges stayed unchanged.

## Reproduction

Run [the browser benchmark](../../scripts/postflop/browser-benchmark.js)
on the isolated local development server with navigation enabled, a
0.005 target, and a fresh worker for each solve. Use the same Chrome
instance throughout. The measurement includes startup and result delivery.
It excludes React rendering and the subsequent navigation requests. The
browser can cache downloaded assets. The reference machine was a ten-core
Apple M5 with 16 GiB and ten compute lanes. No build or other benchmark
ran alongside timed solves. Other laptop activity was uncontrolled.

The new worker ran the first and last groups. The previous worker ran
the two middle groups.
Each started after a page reload and the same pause. Each ran two 64-hand
solves then one 128-hand solve. Only the generated packages were exchanged.
The JSON also includes initial observations made at different times before
the comparison. Use the matched groups to estimate the change in cost.
The after-idle series started after 135 seconds without benchmark work and ran
12 separate 64-hand solves without pauses. The training-only comparison
ran next. A separate uninterrupted 30-solve series then ran on the app
worker without another cooldown, followed by one 128-hand solve.
