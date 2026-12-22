# Paired river traversal and extended flop training

**The 128-hand flop missed ten seconds in all four final trials.**
The median was 22.01 seconds, including 19.87 seconds of training.
At that rate, reaching ten seconds with the same setup and checks
would require cutting training time by roughly 60% again.

| Hands per player | Final worker trials | Median | Range | Longest Check request |
| ---: | ---: | ---: | ---: | ---: |
| 128 | 4 | 22.01 s | 21.57–22.40 s | 0.42 ms |
| 256 | 2 | 46.42 s | 45.40–47.44 s | 0.59 ms |

The four 128-hand solves ran first, immediately followed by the two
256-hand solves. With the 256-hand budget reduced to the previous
ten-lane estimate of 1,450,319,360 bytes, the same worker used the
previous training schedule. It reproduced the original snapshot in
95.09 seconds. This single fallback run measures the combined cost of
the previous training schedule, extra updates and repeated all-in walks.

A separate alternating comparison isolated the cost per 128-hand update.
Over 208 updates, training fell from 26.41 to 20.33 seconds
(**23.0% less time**). The new binary won 24 of 26 windows.
Each window ran the same eight updates on both binaries, reversing the
order each time. Only one session trained at a time. Both checked after
128 and 208 updates and returned identical final snapshots. Initialization
and checks are excluded from this comparison.

Absolute times varied substantially across sessions. The previous build
ran twice at 12.91 and 14.07 seconds for 128 hands and once at 46.77
seconds for 256. A preliminary paired implementation recorded 15.22
seconds at 128 hands and 24.17 seconds at 256. A second preliminary
128-hand trial lost foreground status. The final series used a fresh
isolated Chrome instance after an idle interval. Compare the alternating
windows to estimate traversal savings. The separate worker series
describe observed latency under different laptop conditions.

## Game and qualification

[Raw trials, fixture and strategy keys](../../data/postflop/dcfr-extended-2026-12-21.json)
cover Ac Jd 7h with a 2 BB pot, 100 BB behind per player, a 1 BB bet and
all-in on each street, and no raises. Each hand is a weighted private
combination. The 256-hand fixture extends the [128-hand ranges](../../data/postflop/dcfr-wide-2026-12-19.json)
in order. Both sizes retain 338,654 public nodes and 2,402 ordered board
contexts. Neither timing applies to arbitrary betting trees.

Standard requires the sum of both players' best-response gains (NashConv)
to be at most 0.01 BB. The exact check covers every compatible private deal,
runout and action in this game. Extra bet sizes can change exploitability.

| Hands per player | Updates | OOP gain | IP gain | NashConv | Share of pot |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 128 | 208 | 0.005572 BB | 0.003898 BB | 0.009470 BB | 0.4735% |
| 256 | 216 | 0.005331 BB | 0.003297 BB | 0.008627 BB | 0.4314% |

At update 128 the respective sums were 0.020251 BB and 0.020821 BB.
Both required more training. All arithmetic in the shipped solver stays
in double precision. An experimental mixed-precision implementation for
final fold/call updates passed at 0.4780% after 208 updates. In alternating
eight-update blocks it took 11.97 seconds versus 11.75 for the
double-precision candidate, so it was excluded.

## Why traversal costs less

The solver compiles blocker additions and rank boundaries once per board,
keeps compact offsets when they fit and stores tie details only for hands
that need them. On an eligible river, two sibling wagers use the same card
indexes. Threaded WASM evaluates their reach vectors in separate SIMD lanes
and applies each regret update in order. Hands with near-total blocker
cancellation still use direct summation. The general sweep remains available
when an index exceeds its storage allowance.

The 128-hand strategy and both best responses are unchanged. At 256 hands,
the [extended schedule](postflop-core-contract.md#m4-joint-flopturnriver-extension)
also replaces repeated all-in training walks with precomputed exact conditional
payouts. This changes the floating-point reduction order and the trained
strategy. The previous schedule took 256 updates and achieved 0.4929%.
Its replay remains available. Full best-response checks and navigation
use the card-by-card evaluator.

## Reproduction

Use the [browser benchmark](../../scripts/postflop/browser-benchmark.js)
with navigation enabled and `targetPotFraction` set to 0.005 on the
cross-origin-isolated local development server. The machine was an Apple
M5 with 16 GiB and ten compute lanes in headless Chrome 159. The default
512 MiB budget refused both games before allocation. Select 1 GiB for
128 hands and 2 GiB for 256. The ten-lane projections are 843,812,062 and
1,528,842,462 bytes. These projections cover solver storage, not browser RSS.

Each timed solve used a fresh worker. Elapsed time includes initialization,
training, qualification and first-result delivery. It excludes React
rendering and the two subsequent Check requests. The browser may cache
downloaded assets. No other benchmark or build ran during timing.
Other activity on the laptop was uncontrolled.

The 32-, 64- and 128-hand controls retained their previous snapshots.
All four final widths matched full ten-lane native replays, including
the strategy keys and both best responses. Five additional asymmetric
turn and river cases matched native results after 19 updates. A separate
128-hand keyboard submission showed the ten-second warning, then delivered
a usable result in 20.73 seconds. Check and Undo worked across desktop
and mobile widths.
