# River priorities and wide-flop DCFR

The 1,176-by-1,176 solve took **50.33 seconds** at the Standard
0.5% NashConv target. It misses ten seconds. Training took 46.48
seconds (92.4% of the total). Reaching ten seconds on this game would
require a further 5.03× increase in overall throughput. If preparation,
checks and delivery stay fixed, training has 6.16 seconds available.
That covers about 15 complete updates at the observed 401 ms per update.
This solve required 116 updates. Reordering the queue alone cannot
cover the difference.

## Production browser benchmark

| Hands each | Previous (s) | New (s) | Time saved | Iterations | NashConv / pot | WASM (MiB) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 512 | 18.917 | 13.848 | 26.8% | 100 | 0.4855% | 742.8 |
| 768 | 32.099 | 23.357 | 27.2% | 108 | 0.4824% | 1,115.5 |
| 1,176 | 67.042 | 50.326 | 24.9% | 116 | 0.4925% | 1,662.8 |

| Hands each | Preparation (s) | Training (s) | Qualification (s) | Previous training (ms/update) | New training (ms/update) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 512 | 0.460 | 12.372 | 0.983 | 154.7 | 123.7 |
| 768 | 0.688 | 21.300 | 1.345 | 248.9 | 197.2 |
| 1,176 | 1.379 | 46.485 | 2.425 | 509.3 | 400.7 |

The [previous session](dcfr-accelerated-2026-12-27.md) and this one
used identical game keys on the same 10-core Apple M5 with 16 GiB RAM.
The pot is 2 BB on Ac Jd 7h with 100 BB behind. Each player may bet 1 BB
or move all-in on each street, with no raises. The largest game includes
all 49 × 48 / 2 private combinations per seat. Incompatible deals are
excluded. The combined best-response gain must be at most 0.010 BB.
The bound covers this configured game. A wider action tree can change
both deviation gains and compute cost.

The [measurements](../../data/postflop/dcfr-priority-2026-12-28.json)
cover one foreground headless Chrome 159 run per size, in increasing
order, after at least 50 seconds without competing tests or builds.
Each fresh worker used ten compute lanes and a 2 GiB budget on a
cross-origin-isolated page. The clock runs from worker creation to
qualified root delivery. Startup and messages explain the difference
between phase sums and elapsed time. WASM memory is the linear buffer
at delivery. Session load, temperature and asset caching can affect
times. These single runs do not establish typical or tail latency.

Opening Check and repeating it took 2.19 ms and 1.24 ms in the largest game.
Keyboard submission with both ranges set to `random` in the development
app took 64.29 seconds to a usable frame. The game and strategy keys
matched the production worker. Every production snapshot matched the
corresponding native replay, including both response gains.

## Where river deviations matter

We replayed the preceding accelerated schedule on all 1,176 combinations
and measured [all 441 turn histories](../../data/postflop/river-priority-attribution-2026-12-28.json).
The nine betting lines each have 49 possible turn cards. Each row includes
every legal river card.

| Update | Gain from allowing river deviations (BB) | Top 3 betting lines | Top 50 of 441 | Top 100 of 441 |
| ---: | ---: | ---: | ---: | ---: |
| 64 | 0.019830 | 42.0% | 24.5% | 40.4% |
| 112 | 0.008546 | 41.4% | 24.3% | 38.6% |
| 120 | 0.007533 | 41.8% | 23.0% | 37.7% |

The BB column subtracts the best response restricted to deviations
through the turn from the unrestricted response. To compute the shares,
hold the earlier actions of each full best response fixed. At each
turn history, sum the river best-response value minus the frozen
continuation value over private hands, weighted by earlier reach.
The two measures differ because allowing later deviations can change
earlier choices. At 120 updates the local gains summed to 0.009182 BB.
Changing earlier choices cost 0.001649 BB, leaving 0.007533 BB of
additional value. Only 19 of the top 50 histories at update 64 were
still in the top 50 at update 120.

Even with both players following the original profile through the turn,
eliminating the entire local gain at the top 44 histories at update 64
would leave 0.010982 BB at the untouched histories alone. This bound
assumes the earlier profile remains fixed. It explains the risk of
spending most training time on a small set of lines.

## What changed

- The [priority schedule](postflop-core-contract.md) estimates the gain
  from changing river decisions using the five existing showdown
  calculations. A rotating sixteenth of private rows informs the queue.
  It trains every private row, board and action on each player walk.
- Up to 147 turn jobs from separate flop betting histories share a queue.
  Jobs with larger estimated gains start first. Independent jobs write
  disjoint slices and reduce results in the original card order.
- The solver reduces the weight of very large river bets and increases
  that of calls against large bets. It checks the actual normalized
  average strategy with both full f64 best responses. New strategies
  can differ. Earlier schedules remain available for explicit replay.
- The threaded kernel packs four updated hands together, accumulates
  card totals in canonical combo order and clears only blocked rows on
  full indexes. The queue fits within the existing chance-job allowance.

The worker now schedules the first full evaluation at 100, 108 or 116
updates based on width. Those intervals were selected from native tests
on these games. An earlier evaluation would have missed the target on
each case at 96, 104 and 112 respectively. Other games can require more
checks. A miss keeps the worker training.

The timing comparison includes all changes. It does not isolate the
effect of ordering jobs. The order by itself preserves the strategy.
The wager weights can change how quickly a solve qualifies.

## Rejected shortcuts and reproduction

On the 128-hand tuning fixture, the control reached 0.5054% at update
112. One priority trial refreshed the lowest-scoring 40% every third
update and the next 35% every other update during updates 9–64.
It reached 1.1672% at update 112. The lightest four-update trial passed
at 0.4907%. Adjusting large wager weights while keeping every update
reached 0.4174%. The production worker never substitutes stale values.
The diagnostic trials and their parameters are in the measurements file.

1. Follow the [compact benchmark recipe](dcfr-compact-2026-12-27.md#reproducing-the-study)
   for the games and worker harness. Use 512, 768 and 1,176 hands in order,
   one run per worker, navigation enabled and a 600-second harness limit.
2. Replay the same game, options and reported iteration count with the
   parallel release `river` binary, `RAYON_NUM_THREADS=9` and
   `trainingSchedule` set to `wide-flop-priority`.
3. Run `node --test scripts/postflop/dcfr-priority.test.mjs` to reconcile
   all 441 rows with the previous restricted responses, recompute ranking
   overlap and check the production measurements.
