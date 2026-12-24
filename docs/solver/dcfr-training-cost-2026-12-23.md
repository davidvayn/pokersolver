# What limits 128-hand DCFR training in browser WASM

The existing solver averaged **5.91 seconds** in five fresh 128-hand
games across two experiments. Its fastest run took 5.47 seconds. The
five-second target remains open. The most promising change in isolated
testing saved only 29 ms on average in two complete solves. The production
solver is unchanged.

[Raw measurements](../../data/postflop/dcfr-training-cost-2026-12-23.json)
include the production worker trials, fixed-work comparisons,
strategy snapshots, sample counts and the unsuccessful parameter trials.
The baseline is `571f9d80a`.

## Complete solves with the SIMD mask experiment

The fixture is Ac Jd 7h with 100 BB behind a 2 BB pot. The bet choices
are 1 BB and all-in on each street with no raises. Both players have the
listed number of live weighted combinations. The allowed sum of both
players' best-response gains is 0.01 BB (0.5% of the pot). The 128-hand
game has a 1 GiB budget and the 256-hand game has a 2 GiB budget.
The guarantee is limited to this betting tree.

Timings are seconds from fresh worker creation to delivery of the first
qualified view. Training and verification are arithmetic means. Each run
used a foreground tab in isolated headless Chrome 159 on a ten-core
Apple M5 with 16 GiB and ten solver lanes. The production JavaScript
was fixed and only the threaded WASM package varied.

| Hands per seat | Package | Worker times | Mean | Training | Verification | Updates | NashConv / pot |
| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: |
| 128 | Current | 5.492, 6.118, 6.340 | 5.983 | 5.521 | 0.286 | 196 | 0.49493% |
| 128 | Mask trial | 5.826, 5.908, 6.316 | 6.017 | 5.545 | 0.285 | 196 | 0.49493% |
| 256 | Current | 15.241, 17.446 | 16.344 | 15.220 | 0.710 | 192 | 0.47872% |
| 256 | Mask trial | 13.534, 20.134 | 16.834 | 15.834 | 0.702 | 192 | 0.47872% |

At 128, the previous and experimental packages alternated in pairs, with
the order reversed in the middle pair. At 256 the experimental package
ran first and last. Every snapshot matched the corresponding
[prior release](dcfr-river-checks-2026-12-22.md). Temperatures and
background activity varied. The previous study measured 7.09 seconds
for this same 128-hand binary. This run's lower time is not a code gain.

The mask trial tested whether any active SIMD lane needed a direct f64
correction before extracting individual lane bits. The check saved
1.26% over 196 matched updates, with faster times in 18 of 25 blocks.
The change was too small to distinguish from normal variation in the
full solves. The mask trial was dropped.

## The five-second budget

Pooling the three production baselines above with the two from the
paired-history test below gives 5.446 seconds of training and 0.465 seconds
of other work. Five seconds at that rate allows about **163 updates**.
At update 160 the baseline had a full gap of 0.01349 BB (0.674% of pot).
Stopping there fails the requested quality limit. Holding the update count
fixed requires reducing the cost of each iteration from **27.78 ms to
23.14 ms**, a 16.7% cut for this session. The previous session required 32%.

A useful next target is a **single pass over the rank and blocker
indexes for all five outcomes**. Today the check/check calculation uses
f64 arithmetic and the four wagers share a separate f32 SIMD pass. The
previous attempt at fusing them [slowed training](dcfr-river-checks-2026-12-22.md).
A new layout needs to reduce memory loads and writes across both passes.
Saving 16.7% of training from the payoff work alone would require
roughly 30% less time in those kernels, including any data reordering.
Measure that cost with independent reaches before changing the traversal.
A change to training arithmetic requires its own strategy identity and
exact qualification.

## Where the time goes

A single iteration walks the game for each player. On this tree there
are three flop histories that reach the next betting round, three turn
histories per flop history and 49 × 48 possible ordered public runouts
before private blockers. The upper bound is 42,336 river openings per
iteration. Across 196 updates that is **8,297,856 river openings**. Each
evaluates check/check plus four wager outcomes for up to 128 hands.
The resulting upper bound is 5.31 billion hand and outcome combinations.
Some rows are blocked and some branches have zero reach. The solver
already uses blocker sums and rank prefixes to avoid comparing every
private hand with every opposing hand.

The table below isolates the cost of an extra calculation. We built two
throwaway versions of the threaded module. One repeated only the f64
check/check calculation and the other repeated only the four-way wager
calculation. Both repeated calls used the same inputs and scratch buffers,
and only the last result fed the normal regret update. Each pair used
the same number of updates. Every pair returned identical snapshots.

| Hands | Updates | Extra computation | Baseline training (s) | Repeated work (s) | Increase |
| ---: | ---: | --- | ---: | ---: | ---: |
| 128 | 196 | Check/check | 7.628 | 8.969 | 17.6% |
| 128 | 196 | Four wagers | 8.372 | 11.131 | 33.0% |
| 128 | 128 | Check/check | 3.699 | 4.477 | 21.0% |
| 128 | 128 | Four wagers | 3.799 | 5.274 | 38.8% |
| 256 | 64 | Check/check | 5.285 | 6.675 | 26.3% |
| 256 | 64 | Four wagers | 5.724 | 7.115 | 24.3% |

These percentages measure the cost of a second call with warm data. They
cannot directly predict savings from eliminating the first call. The
shorter runs are diagnostics and did not qualify. Training timings exclude
startup, checks and navigation. The separate builds share machine resources
and alternate the order of eight-update blocks, with a final four-update
block at 196. No two sessions train at the same time.

A second diagnostic timed 267,722 visits to river nodes whose public node
index was a multiple of 31. Within those samples, the four-way showdown
took 34.0%, the check/check showdown 22.8%, our policy and regret updates
26.1%, the opponent reach split 14.1% and setup 3.0%. These percentages
include timer overhead. They describe the sampled calls only.

The sum of turn job durations divided by the elapsed time across the
two parallel walks averaged 9.56 on a ten-lane pool. This measures jobs
in progress, including time when a thread could be descheduled. It does
not measure CPU utilization. Even ideal balancing of this queue has
little room to improve the elapsed time.

## Experiments

- Processing the same final board across histories on the same core
  preserved the strategy but cost 13.1% more time. The extra work involved
  storing and restoring the reaches across betting histories.
- Reusing the river payoffs for a second local regret pass reached
  0.01898 BB at update 196. A cheaper second pass through the earlier
  streets reached 0.01537 BB. The limit was 0.01 BB.
- When a wager lane had at most two live opponents, computing those values
  directly let check/check take its place in the four-way sweep. The full
  check still measured 0.01031 BB at 196. It passed at 208.
- Twelve variants of street-specific discounts and action weights all
  missed at update 172. The best reached 0.01178 BB. Four variants of
  pairwise regret weighting missed at 196. No threshold was relaxed.
- Splitting out pure or uniform policies to avoid division lost 10.1%.
  Moving the first player's regret discount to the start of its next
  turn lost 0.75%. Training with a reciprocal or deriving the other
  binary probability by subtraction changed the learned policy and
  produced no meaningful speedup.

The raw `streetDiscounts` parameters are the three negative regret factors
for unopened streets, the response factor, three all-in multipliers, the
regular wager multiplier, the small call weight, transition time, positive
power multiplier and average exponent. The `pairwiseRegret` parameters
are flop, turn and river mixing, wager exponent, small call weight and
large call weight. Negative mixing uses an unnormalized weighted payoff.
All experimental training variants used the complete game for verification.

## Sharing rank calculations between histories

A separate experiment measured how much time could be saved if two
different reaches were already available on the same board. Both versions
added a second f64 showdown for the opponent's smaller wager next to the
usual check/check showdown. Each wrote both sets of values and compatible
masses to independent buffers. Only the original check/check result
affected training. The two builds compared two
calls to `check_mass_into` with one call to `values_pair_into`.

| First package | Two calls (s) | Paired call (s) | Reduction |
| --- | ---: | ---: | ---: |
| Two calls | 6.414 | 5.652 | 11.9% |
| Paired call | 6.946 | 6.094 | 12.3% |

All 50 timed blocks favored the paired call. These are training
measurements for a diagnostic workload that includes an additional
showdown. The comparison does not include the cost of bringing two
different histories to the same point in the traversal.

We then paired two actual river continuations of each turn. Check/check
and bet/call have the same depth and compatible runouts. Check/bet/call
runs separately. Each history retains its own ranges, regrets, averages
and order of summation. In a separate count, 56,400 pairs and 55,968
single visits were observed over the first four updates. This covers
66.8% of the visits to the batched kernel with pairs.

| Training trial | Baseline seconds | Candidate seconds | Reduction |
| --- | ---: | ---: | ---: |
| Stage two histories | 5.228, 5.756 | 5.157, 5.610 | 1.97% |
| Reuse the opponent reach buffers | 5.430, 5.841 | 5.415, 5.592 | 2.35% |

The final fresh-worker comparison ran the baseline, the reuse trial
twice and the baseline again. The current production package took
5.474 and 6.131 seconds. The reuse trial took 5.737 and 5.810 seconds.
The **29 ms difference in means** is much smaller than the run-to-run
variation. All four snapshots matched exactly. The experimental staging
code adds per-lane temporary storage and would need its own working-memory
audit and wider game coverage before release. It is excluded from the app.

## Reproduce the comparison

Use the previous [river check study](dcfr-river-checks-2026-12-22.md)
for the weighted games, app worker protocol, isolation headers and budgets.
Build the release at `571f9d80a`. Keep a copy of its threaded package as
`baseline`. For the two cost experiments, build separate disposable
copies. In [river_batch.rs](../../postflop-core/src/river/training/river_batch.rs)
repeat exactly one of the following statements immediately before itself.

- For check/check, repeat the complete `kernel.check_mass_into(...)` call.
- For the wager outcomes, repeat the complete
  `kernel.batched_river_into(RiverBatch { ... })` call, constructing a
  fresh argument with the same borrowed slices.

Use `std::hint::black_box(kernel)` as the receiver of the added call
to keep the compiler from eliminating the experiment. Leave the original
call in place. Rebuild each candidate with the same threaded build command
and serve its package next to the baseline. No diagnostic code belongs in
the deployed solver.

Serve [the comparison module](../../scripts/postflop/dcfr-training-pair.mjs)
next to the two package directories on a local cross-origin isolated
origin. In a fresh dedicated module worker for each pair, run the following
with the game from the 128-hand fixture. Terminate the worker after it
returns, and run pairs serially. Keep the page in the foreground.

```js
import { compareTraining } from './dcfr-training-pair.mjs';

self.onmessage = async ({ data: game }) => {
  const result = await compareTraining({
    baselineUrl: './baseline/postflop_core.js',
    candidateUrl: './candidate/postflop_core.js',
    threads: 10,
    iterations: 196,
    request: {
      game,
      trainingSchedule: 'wide-flop-batched',
      options: { targetPotFraction: 0.005, memoryBudgetBytes: 2 ** 30 },
    },
  });
  postMessage(result);
};
```

Use the `wide-flop-batched-extended` schedule, a 2 GiB budget and
192 updates for the complete 256-hand comparison. Inspect both
`identical` and `snapshots.baseline.quality.qualified`. A matching
unqualified result is useful only for a fixed-work diagnostic. Run
`node --test scripts/postflop/dcfr-training-pair.test.mjs` to validate
the comparison order and the recorded measurements.
