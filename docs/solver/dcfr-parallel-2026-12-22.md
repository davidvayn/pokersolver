# Parallel flop training and wider river batches

On the weighted 100 BB rainbow flop, the 256-hand solver passed the
0.5% NashConv limit in 192 updates instead of 216. The 128-hand
strategy stayed identical and still required 196 updates. The
five-second target remains open.

[Raw observations](../../data/postflop/dcfr-parallel-2026-12-22.json)
include the solver identities, memory estimates, allocator peaks, navigation
times and native checks. The baseline is `5d1853b45`.

## Full solves

Fresh foreground workers on a 10-core, 16 GiB Apple M5 in isolated headless
Chrome 159, using ten compute lanes. All times are seconds. The clock
starts at worker creation and stops on delivery of a qualified root view.
Training and qualification columns show medians. Each board used a 2 BB
pot with a 1 BB bet and an all-in available per player on each street,
with no raises. No solved strategy was reused. Budgets were 512 MiB at
64 hands, 1 GiB at 128 and 2 GiB at 256.

| Combos per seat and board | Worker time | Training | Qualification | Updates | NashConv / pot |
| --- | ---: | ---: | ---: | ---: | ---: |
| 128 Ac Jd 7h, baseline | 7.55, 7.85 | 6.99 | 0.44 | 196 | 0.49493% |
| 128 Ac Jd 7h, current | 9.22, 9.14, 9.14 | 8.40 | 0.51 | 196 | 0.49493% |
| 256 Ac Jd 7h, baseline | 27.99 | 25.18 | 2.38 | 216 | 0.43137% |
| 256 Ac Jd 7h, current | 19.10, 21.95 | 19.09 | 1.09 | 192 | 0.47872% |
| 64 Ac Jd 7h, current | 6.31 | 5.71 | 0.45 | 212 | 0.48675% |
| 128 Jd Jh 3c, current | 11.48 | 10.59 | 0.70 | 180 | 0.46624% |
| 128 Kc Jc 7c, current | 11.46 | 10.61 | 0.66 | 188 | 0.46481% |

These development-worker samples were taken before and after building
and testing. Background load and device temperature were uncontrolled.
The later 128-hand runs were slower than the earlier baseline. To separate
that variation from the code change, a second comparison kept the production
worker JavaScript fixed and changed the scalar and threaded WASM packages
together. The two versions used separate loopback origins with identical
isolation headers and fresh workers. On this 128-hand input the worker
selects the same schedule and budget for either package.

| Production worker order | Full worker time |
| --- | ---: |
| Previous | 6.61 |
| Current | 6.10 |
| Current | 7.21 |
| Previous | 7.64 |

The 128-hand production averages were 7.13 s previously and 6.65 s
currently (6.7% less time). All four runs returned
the exact same strategy. The samples are too small for a latency guarantee.

The 256-hand production comparison used **one build**. The 2 GiB budget
selected extended batching. Limiting the budget to the preceding schedule's
exact estimate selected that fallback with the same ten lanes. Each path
returned the same strategy as its development-worker counterpart.

| Production worker order | Full worker time |
| --- | ---: |
| Extended batching | 17.13 |
| Fallback | 30.58 |
| Fallback | 35.54 |
| Extended batching | 26.23 |

Extended batching averaged 21.68 s against 33.06 s for the fallback
(34.4% less time). The new strategy has a larger measured gap
(0.47872% versus 0.43137%). Both clear the requested 0.5% limit.

## Interaction and memory checks

A separate keyboard submission of the 128-hand game took 12.19 s
to a usable UI frame after the sustained timing run. The ten-second warning
appeared. Desktop Check and mobile Undo worked at 1440 and 390 CSS pixels
respectively. The only logged browser error was a favicon 404 from the
temporary benchmark server. The longest first or repeated Check request on the
new development workers was 0.65 ms. Each native replay reproduced
the complete browser snapshot. All 64- and 128-hand snapshots also matched
the preceding release, including the paired and monotone boards.

At a 1,528,842,462-byte budget the worker fell back to the preceding
256-hand schedule and reproduced its exact result. The extended batch
plan needs 1,529,437,758 bytes. The 512 MiB test still refused the 128-hand
game. This work does not compress training tables or make a full range of
1,176 combos per seat fit the 2 GiB setting.

## Matched training

Only one package trained at a time. The two sessions alternated in blocks of
eight updates, switching the order after each pair. The times exclude
startup, checkpoint evaluation, hashing and navigation.

| Combos | Updates | Previous seconds | Current seconds | Time saved | Faster blocks |
| --- | ---: | ---: | ---: | ---: | ---: |
| 128 | 200 | 12.69 | 11.69 | 7.9% | 21/25 |
| 256 | 216 | 35.31 | 27.33 | 22.6% | 27/27 |

At 128 the full snapshots after 200 updates matched bit for bit.
At 256 the current policy passed after 192 updates at 0.00957446 BB.
The prior policy was still at 0.01050775 BB. Both ran through 216 for
the equal-work comparison. At 128, the gap at update 128 was 0.01974686
BB. Simply stopping there would almost double the allowed gain.

## Why the solver does less work

The solver used to start a separate group of turn jobs for each path
through the flop. A fast core that finished its last turn had to wait for
the slowest one before helping with the next path. A single queue now
makes up to 147 turn jobs available on each player's walk. The jobs work
on separate regret and average rows. Each flop branch still adds the 49
turn results in the original order. Larger betting trees keep the
per-branch queue. The new temporary vectors fit in the 512 KiB already
reserved for navigation values, which the solver releases before training.

The second walk still reads the first player's updated regrets before
discounting them. It no longer needs to reread and rewrite that player's
average. The owner discounts each average immediately after adding to it,
while the row is already in use. The same rule applies to zero-reach rows.

For 129–256 live combos on the larger side, the solver can now use the
four-way river payoff calculation introduced in the
[128-hand implementation](dcfr-batched-2026-12-21.md). Both sides must
have at least 64 combos. The new training schedule changes the learned
policy and has a distinct identifier. Replay of the prior schedules keeps
the previous table limits and training arithmetic. The exact best-response
evaluator, hands, actions, chance cards and stopping criterion are unchanged.
See the [selection rules](postflop-core-contract.md).

## Other experiments

These were isolated prototypes on the 128-hand rainbow flop. They are
excluded from the shipped packages. One BB is 1,000 chips and the pot was
2 BB, so passing required a total gain at most 0.01 BB.

- Reusing selected river continuations made individual updates cheaper,
  but the gap was still 0.02755 BB after 216 updates. Two changes to the
  regret update rule reached 0.04145 and 0.03760 BB at 196.
- Using f32 throughout more of the traversal cut time per update in a
  short comparison. It missed at 196 with 0.01048 BB and passed at 204
  with 0.00979 BB. Reducing storage precision alone missed at 196 with
  0.01003 BB. Neither demonstrated a better complete solve than the
  combined queue and average changes with the same replay coverage.
- Extra private-card compatibility masks on top of the combined changes
  saved only 0.34% across 200 updates and won 11 of 25 windows. Combining
  three row updates and packing SIMD inputs separately also failed to
  produce a consistent gain.
- Ten discount and wager-weight trials missed at 176 updates. In the
  data, the first four parameters are the transition time, negative
  response discount, average exponent and positive regret multiplier.
  The next four multiply river shove, ordinary bet, ordinary call and
  large call weights. The last four do the same on earlier streets.
  Omitted multipliers default to one.

## Reproduction

Run `npm run build:postflop-core:threaded`, `npm run test:postflop-core`
and `npm run dev`. In a foreground, cross-origin isolated Chrome tab on
`/solver`, run the [worker harness](../../scripts/postflop/browser-benchmark.js)
with navigation enabled and `targetPotFraction` set to 0.005. Use the
[64- and 128-hand ranges](../../data/postflop/dcfr-wide-2026-12-19.json),
[256-hand range](../../data/postflop/dcfr-extended-2026-12-21.json) and
[additional 128-hand boards](../../data/postflop/dcfr-batched-2026-12-21.json).
Use the byte budget in each group. Wait for the worker to terminate
before starting another solve. For the production checks, use the worker
and supporting chunks emitted by `npm run build` under `/_next/static/`.
For 128, serve a second copy with both WASM assets from the baseline
commit. The JavaScript bindings were unchanged. For 256, select the
fallback by budget as above. Use one worker per row in the recorded order.

To isolate training, serve the two threaded packages under different URLs
with the same isolation headers. In a dedicated module worker, initialize
each package and its nine-thread pool once. Create both `RiverSession`
objects using the same game and options. Use `wide-flop-batched` for
both 128-hand sessions. At 256 use `wide-flop-extended` for the baseline
and `wide-flop-batched-extended` for the new session. Time only synchronous
`step(8)` calls with `performance.now()`. Start with the old package,
reverse the order after each pair, and call `checkpoint()` outside the
timed region at the recorded update counts.

For native replay build the `river` binary with release features
`parallel,allocation-tracking` and set `RAYON_NUM_THREADS=9`. Supply the
same game, schedule, options, iterations and checkpoint counts on stdin.
Compare the entire final snapshot. Run
`node --test scripts/postflop/dcfr-parallel.test.mjs` to check the saved
measurements against prior policies and native results.
