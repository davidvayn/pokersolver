# Immediate river opening values on wide flops

With all 1,176 hands per player, the production browser worker reached
**0.4750% NashConv in 57.87 seconds**. The previous worker took
56.09 seconds on a rerun. Both solved the same game. The new version
still misses ten seconds. It used eight fewer updates, but each update
cost about 11% more in this run. The full-range time rose 3.2% in
the consecutive series. See the separate full-range run below.

## Time to a usable strategy

| Hands each | Priority (s) | Adaptive (s) | Time saved | Updates | NashConv / pot | WASM MiB |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 512 | 13.661 | 11.961 | 12.4% | 100 → 88 | 0.4758% | 742.7 |
| 768 | 24.013 | 22.016 | 8.3% | 108 → 100 | 0.4742% | 1,115.5 |
| 1,176 | 56.093 | 57.865 | -3.2% | 116 → 108 | 0.4750% | 1,662.9 |

| Hands each | Setup (s) | Training (s) | Qualification (s) | Priority ms/update | Adaptive ms/update |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 512 | 0.457 | 10.546 | 0.924 | 122.2 | 119.8 |
| 768 | 0.753 | 19.905 | 1.335 | 201.0 | 199.0 |
| 1,176 | 1.351 | 53.652 | 2.815 | 445.8 | 496.8 |

Training consumed 53.65 seconds (92.7%) on the full game. Keeping
other costs fixed leaves 5.79 seconds to train. That buys about
11 updates at the measured rate. To fit all 108 updates,
each would need to take 53.6 ms. Each took 496.8 ms here.
The tree contains 350,946,624 combo-action cells across the two seats.
At update 16, full-range NashConv was still 8.40% of the pot. Reducing
the iteration limit to meet the time budget would fail qualification.

This benchmark uses Ac Jd 7h, a 2 BB starting pot, 100 BB stacks, one
1 BB bet and an all-in on each street, with raises disabled. All legal
runouts are included. The reported bound applies to this betting tree.
The smaller fixtures are deterministic subsets. The full one contains
all 49 × 48 / 2 private card pairs per seat. General play with more
bet sizes or different boards can behave differently.

The [measurements](../../data/postflop/dcfr-adaptive-2026-12-28.json)
contain a fresh production worker per width, run in ascending order with
ten lanes, an explicit 2 GiB budget and cross-origin isolation. We ran
the new series first and the previous production bundle second, with
an idle break before each series. Both ran in foreground headless
Chrome on the same 10-core Apple M5 with 16 GiB. Elapsed time starts
at worker creation and includes qualification and root delivery.
The phase counters exclude some messaging and delivery overhead.
Temperature, background load and cache state can affect these single
observations. The [previous report](dcfr-priority-2026-12-28.md)
records a separate session.

Selecting Check and repeating it after the full solve took 2.65 ms and 1.51 ms.
Submitting the development form by keyboard with both ranges set to
`random` took 47.03 seconds to display a usable frame and returned
the same strategy and game keys as the production worker.

## Running the full range separately

For a second comparison we reversed the order and let the machine sit
idle for 70 seconds before each 1,176-hand run. Priority took 40.41
seconds and adaptive took 38.50 seconds, a 4.7% reduction. The two runs reproduced
their respective game keys, strategy keys and full response gains.
The isolated priority measurement was 15.68 seconds faster than the
same strategy at the end of the series. These observations cannot
separate the effects of machine load, thermal state and execution order.
The browser uses adaptive training by default on eligible wide games
because it qualified in fewer updates at all three widths and improved
time on a standalone full-range spot. These data do not establish a
consistent full-range latency improvement. The single-spot training
cost was 327.6 ms per update. Even at that rate, ten seconds would cover
only about 21 updates after setup, verification and delivery.

## Training change

An earlier decision needs a value for each continuation. In the direct
river kernel we already know the payoffs for checking, betting and
shoving. After updating an opening player's regrets, the solver computes
the policy those new regrets imply and returns its expected payoff to
the parent on the same walk. The old policy still determines the regret
baseline, the reach probabilities and the strategy added to the average.
Fold/call decisions retain the original update order. This is a selective
adaptation of [instant updates in CFR](https://realworld-sdm.github.io/paper/27.pdf).

The adaptive schedule doubles initial regret magnitudes at decisions
with no outstanding bet. It leaves the seed action probabilities and
initial average mass unchanged. Cubic averaging retains more early
information than the prior fourth-power schedule. No extra predictor
table or terminal evaluation is needed. The compact memory bound, queue
order rules, full game and frozen f64 verification stay intact.
`wide-flop-priority` still replays the previous algorithm.

## Why only the opening decisions changed

These are exact frozen-policy checks on an instrumented, threaded
128-hand fixture at update 96. They screen training choices and exclude
timing comparisons. A smaller number is better.

| Update rule | NashConv / pot |
| --- | ---: |
| Priority control | 0.5502% |
| Immediate values at all decisions | 0.9083% |
| Immediate river openings and responses | 0.8689% |
| Immediate river responses only | 0.5232% |
| Immediate river openings only | 0.4756% |
| Immediate river openings with double opening seed | 0.4186% |

With immediate openings and the stronger seed, the 512-hand pilot reached
0.4451%, 0.4525% and 0.4640% at update 92 with cubic, fourth-power and
fifth-power averaging respectively. These trials informed the choice of
averaging schedule. The final production measurements include every
change together.

## Qualification and reproduction

| Hands each | Early native check | Second check | Last sampled miss | First sampled pass |
| ---: | ---: | ---: | ---: | ---: |
| 512 | 16 at 9.4876% | 48 at 1.3509% | 84 at 0.5161% | 88 at 0.4758% |
| 768 | 16 at 9.3528% | 48 at 1.6705% | 96 at 0.5075% | 100 at 0.4742% |
| 1176 | 16 at 8.3956% | 48 at 1.3983% | 104 at 0.5067% | 108 at 0.4750% |

We used the native results on these three games to choose the initial
worker checkpoints. They are calibration cases. A check that misses the
target schedules further training. Only the full sum of both players'
best-response gains against the same frozen average can qualify the
result. Each production snapshot matched the parallel native replay,
including both response gains. Each control snapshot matched the
previously recorded strategy.

1. Follow the [fixture and worker recipe](dcfr-compact-2026-12-27.md#reproducing-the-study)
   for 512, 768 and 1,176 hands in that order. Use one worker per width,
   navigation enabled, the Standard 0.5% target and a 600-second limit.
   For the control use the production build at `44b533228`.
   Repeat just 1,176 hands for the control and then for adaptive with
   70 seconds between runs.
2. Build the release `river` binary with the `parallel` feature. Use
   `RAYON_NUM_THREADS=9` with the same game and options, the final recorded
   iteration and `trainingSchedule` set to `wide-flop-adaptive`.
3. Run `node --test scripts/postflop/dcfr-adaptive.test.mjs` to reconcile
   the production and control games, native quality checks, both response
   gains, memory bounds and the development form.
