# Sustained browser DCFR measurements

The 64-hand flop still exceeds ten seconds during sustained work. Reducing
the number of full best-response checks saved work on the main fixture.
Training remains the dominant cost.

[Individual results, phases and frozen snapshots](../../data/postflop/dcfr-sustained-2026-12-20.json)
use the [same weighted combinations and games](../../data/postflop/dcfr-wide-2026-12-19.json)
as the previous study. Each player has 100 BB behind a 2 BB pot. The
tree offers a 1 BB bet and an all-in on each street, with no raises.
Standard requires both players' best-response gains to sum to at most
0.01 BB (0.5% of the starting pot). That guarantee covers this tree.
Additional betting sizes can change the result.

## What changed

The worker [schedules expensive checks](postflop-core-contract.md#m4-joint-flopturnriver-extension)
using the last measured NashConv on large, dense flops. Every training pass
still updates the full tree. The schedule can miss an earlier crossing,
especially if a game converges quickly. For example, on Jd Jh 3c the
worker now checked at 224 updates instead of stopping at 208. Its measured
NashConv fell from 0.4610% to 0.4011% of pot. Quick and Balanced, smaller
trees, and the memory fallback retain their previous check intervals.

| Flop | Hands each | Previous updates | New updates | New NashConv / pot |
| --- | ---: | ---: | ---: | ---: |
| Ac Jd 7h | 64 | 224 | 216 | 0.4925% |
| Ac Jd 7h | 128 | 208 | 208 | 0.4735% |
| Jd Jh 3c | 64 | 208 | 224 | 0.4011% |
| Kc Jc 7c | 64 | 224 | 224 | 0.4355% |

For Ac Jd 7h, both widths went from four checks to two. At 64 hands
the exact 128-update check measured 0.020785 BB. At 216 updates the gains
were 0.006086 and 0.003763 BB. The previous 224-update result measured
0.009381 BB total. The original DCFR algorithm remains available at either
iteration count. At 128 hands the entire snapshot is unchanged.

## Timing method

Isolated headless Chrome on an Apple M5 with 16 GiB, cross-origin isolation
and ten compute lanes. Each trial starts a new threaded WASM worker on the
local development server, with navigation enabled in
[the browser benchmark](../../scripts/postflop/browser-benchmark.js).
Times run from worker creation to delivery of the first qualified result.
The browser can reuse downloaded assets. No solution is carried between
trials. No build, test suite or second benchmark ran during browser timing.
Other laptop activity was uncontrolled.

For the matched comparison after the production build, the worker ran
four groups of two 64-hand solves. The new worker ran first and last.
The worker from `6811b18d3` ran both middle groups. Each group started
after a page reload with equal waits. The same WASM packages ran in all
groups. Median latency fell **6.7%**, from **13.34 to 12.45 seconds**.
Median training took 11.41 seconds, down from 11.94. Median qualification
took 0.83 seconds, down from 1.18.

| Ac Jd 7h | Hands each | Trials | Median | Range | Under 10 s |
| --- | ---: | ---: | ---: | ---: | ---: |
| Matched previous | 64 | 4 | 13.34 s | 12.88–13.44 s | 0 |
| Matched new | 64 | 4 | 12.45 s | 12.09–12.95 s | 0 |
| Sustained new | 64 | 12 | 13.72 s | 11.22–15.43 s | 0 |
| Following sustained series | 128 | 2 | 36.12 s | 35.74–36.50 s | 0 |
| New after idle | 64 | 10 | 7.57 s | 6.08–12.23 s | 8 |
| Following ten 64-hand solves | 128 | 2 | 40.80 s | 39.36–42.25 s | 0 |

The 12-run stress series started after other solves. The final ten-run
series started after two minutes without benchmark work. Both used fresh
workers back to back without idle gaps. Each 128-hand pair immediately
followed its 64-hand series. These groups measure sensitivity to load.
Only the alternating comparison above was designed to measure the effect
of changing the worker. The JSON also includes preliminary controls from
the previous build, under different load conditions.

All seven native replays matched the full browser snapshots, including
the previous worker's two main results and the unchanged 32-hand control.
The scalar river controls from 32 through 1,176 input hands retained their
strategy keys. The app's separate keyboard submission took 11.30 seconds
to a usable frame and showed the ten-second warning. Check and Undo
worked at desktop and mobile widths.

The 64-hand run fits the default 512 MiB budget. At 128 hands the serial
base plan already requires 780,400,128 bytes, so the worker refused that
budget. The timed 128-hand runs used an explicit 1 GiB. The app default
stays unchanged.

## Experiments excluded from the worker

Native trials refreshed alternating turn branches or groups of rivers,
retaining the previous values of the other branches during training. Each
trial still evaluated both best responses using every hand and runout. At
224 updates the best of four turn variants measured 0.01815 BB and the
best of four river variants measured 0.02144 BB. Both missed 0.01 BB.
No stale branch values, hand sampling or relaxed quality thresholds are
used in the shipped solver.
