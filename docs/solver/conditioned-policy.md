# History and range model

In Solver, choose **From preflop**, keep **Adaptive + raises**, and open
**Betting tree**. Enable **Use history and range model** before solving.
Live Practice offers the same option in its deep setup. Editing the chart
ranges or betting tree clears the forced schedule. The default and
[original learned policy](learned-policy.md) are still available.

## What changes on a line

The fitted policy initializes a fresh DCFR solve. It sees the legal menu,
street, actor, price and effective stack. It also sees the following inputs.

- The public history distinguishes checked-through streets, which player
  bet, large bets or raises, repeated aggression and changes of aggressor.
  The current betting state and price distinguish responses on this street.
- For each seat the solver starts with every positive-weight chart holding.
  It multiplies the actor's weights by the current packed strategy's action
  probabilities on each edge. A new public card removes hands containing
  that card. Each player's shift in equity and weighted hand percentile
  from the same board's original range, plus remaining mass, contributes
  to a joint range feature. The summaries use the other player's compatible
  starting mass. They compress the inputs to the model only.
- On the river, each hand's equity uses the opposing range after all prior
  actions, excluding incompatible cards. If that range has no compatible
  mass, prediction falls back to the board prior. Flop and turn predictions
  use complete runout equity against the original opposing range and the
  two updated range summaries.

A base table estimates legal action frequencies. Two smaller tables correct
the square roots of the base frequencies for history and range shifts.
A separate class handles all-ins costing more than four pots. The solver
normalizes the scores over the legal actions and splits a shared class
across its available sizes. It never adds a hand or changes a chart weight.

The initializer fills the packed regret and average tables in one walk.
Initial regret units use 0.4 times the starting pot, scaled by public card
probability and the compatible opposing reach. The regret scale has a
floor of 30% of the original compatible mass, rising to full prior mass
with half a pot or less behind. That floor affects the starting strength
of the regrets, never the posterior used for evaluation. The initial
average contributes weight 64 times each player's own realization
probability. Both are discounted from the first DCFR update.

Each combo has independent DCFR state. Qualification uses the frozen
strategy, both full double-precision best responses and all legal public
arrivals. The sum of unilateral gains must be at most 0.5% of the starting
pot at Standard. The bound applies to the selected expanded betting tree.
It says nothing about extra bet sizes or raises outside that tree.

## Fit and verify

The first six [training games](learned-policy.md#reproduce-the-fitted-artifact)
are unchanged. The last two add a 200 BB three-bet pot on Qc 8d 4c and
a 200 BB single-raised pot on Ks 6s 3h. The fitter rejects teachers using
either learned initializer. It accepts only frozen strategies that pass
their own exact check. Labels are weighted by joint reach with card removal
and public chance, plus a small contribution for compatible off-policy lines.

| Additional teacher | Updates | NashConv (% pot) | Compatible decision rows |
| --- | ---: | ---: | ---: |
| 200 BB three-bet | 164 | 0.388126 | 124,195,532 |
| 200 BB single raise | 188 | 0.418784 | 315,577,811 |

In total, 894,672,200 rows from eight related game trees contributed to
the fit. For this run the cold solver's packed averages were temporarily
cached by game key. The fitting step checked the full profile and both
best responses again before accepting each cache. Fitting one game at a
time from checkpoints and fitting continuously produced identical training
states and scores. The command below computes the teachers directly.

The training flops exclude A, J, 7 and unpaired rainbow boards. Ac Jd 7h
is a development benchmark used to tune the prior scale and check schedule.
One board cannot establish generalization.

From the repository root, run the following with the repository toolchains.
The second output is a local resumable fitting state. To resume, supply
the state as a third path and pass only the remaining teachers on stdin.

```sh
node scripts/postflop/learned-teachers.mjs --conditioned > /tmp/conditioned-teachers.json
RAYON_NUM_THREADS=9 CARGO_PROFILE_RELEASE_LTO=off CARGO_PROFILE_RELEASE_CODEGEN_UNITS=12 \
  cargo run --release --locked --manifest-path postflop-core/Cargo.toml \
  --features parallel,fit-policy --example fit_policy -- --conditioned \
  /tmp/conditioned.bin /tmp/conditioned.state < /tmp/conditioned-teachers.json
cmp /tmp/conditioned.bin postflop-core/src/river/initialize/conditioned-policy-v1.bin
cargo test --release --locked --manifest-path postflop-core/Cargo.toml \
  --features parallel,fit-policy --lib --test expanded_full_range
```

The binary uses a two-byte offset per block, in units of 832 bytes.
Identical blocks share storage. Each public decision resolves three offsets
once. The worker can then read the scores directly for all hands without
expanding the table. Model bytes are part of the strategy key. Keep the
v1 file for replay when training a different version. The logical table
including its header occupies 4,822,276 bytes. The dictionary uses 988,348
bytes, with SHA-256
`6624d80454eaf96886a6a542773603f30ac507d27faa25a93a1972867d726535`.

## Browser measurements

Regenerate both packages with `npm run build:postflop-core:threaded`.
Run `npm run build` and serve that production build locally. Generate
the following scripts, then run one at a time on the cross-origin isolated
production origin. Save `globalThis.expandedSpeedReport` as JSON when
`pending` becomes false, before starting the next script.

```sh
node scripts/postflop/expanded-speed-input.mjs --conditioned \
  100-fiveBet 100-fourBet 100-threeBet 100-single \
  200-fiveBet 200-fourBet 200-threeBet 200-single > /tmp/conditioned.js
node scripts/postflop/expanded-speed-input.mjs --conditioned --repeats 3 \
  100-fiveBet 100-fourBet 200-fiveBet > /tmp/conditioned-narrow.js
```

The eight-game series uses a fresh worker on each game. Timing includes
worker startup, model initialization, refinement, qualification and the
first root view. Navigation times a separate request after a check.
The benchmark rejects a different schedule, game or quality target.

### Results on Ac Jd 7h

The [eight-game series](../../data/postflop/expanded-conditioned-2027-01-01.json.gz)
ran in an isolated headless Chrome 159 profile on a 10-core Apple M5 with
16 GB. All games used ten compute threads.
Each row uses the same game key as the corresponding
[original learned run](../../data/postflop/expanded-learned-2026-12-31.json.gz).
The original times are historical measurements on a different run.
Update counts compare the work done by the two schedules, including when
each chose to check the frozen profile.

| Game | OOP / IP | Original (s) | Original updates | New (s) | New updates | Setup (s) | DCFR (s) | Checks (s) | NashConv (% pot) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 100 BB five-bet | 130 / 18 | 0.58 | 24 | 0.67 | 24 | 0.13 | 0.39 | 0.07 | 0.3754 |
| 100 BB four-bet | 144 / 141 | 9.03 | 92 | 17.90 | 120 | 0.34 | 16.59 | 0.93 | 0.4907 |
| 100 BB three-bet | 324 / 320 | 41.70 | 120 | 68.77 | 144 | 1.14 | 65.33 | 2.25 | 0.4857 |
| 100 BB single raise | 621 / 948 | 101.07 | 124 | 145.24 | 144 | 3.00 | 135.21 | 6.97 | 0.4768 |
| 200 BB five-bet | 95 / 120 | 8.83 | 104 | 12.42 | 104 | 0.40 | 11.68 | 0.29 | 0.4752 |
| 200 BB four-bet | 131 / 156 | 19.30 | 108 | 29.11 | 116 | 0.55 | 27.70 | 0.82 | 0.4940 |
| 200 BB three-bet | 284 / 354 | 72.50 | 144 | 92.35 | 148 | 1.40 | 87.78 | 3.12 | 0.4972 |
| 200 BB single raise | 778 / 993 | 233.13 | 232 | 283.60 | 236 | 3.93 | 269.30 | 10.29 | 0.4959 |

After-check navigation took 0.2–2.6 ms. In
[three more trials](../../data/postflop/expanded-conditioned-narrow-2027-01-01.json.gz)
each game reproduced its initial strategy key.

| Game | Three solve times (s) | Median (s) |
| --- | --- | ---: |
| 100 BB five-bet | 0.61, 0.84, 0.82 | 0.82 |
| 100 BB four-bet | 18.15, 17.83, 17.85 | 17.85 |
| 200 BB five-bet | 13.20, 12.07, 11.96 | 12.07 |

The new model reached the 0.5% gate in all eight games without sampling.
Only the 100 BB five-bet game finished consistently within 10 seconds.
In the first series, six games used more updates than the original learned
schedule. The other two tied it. Automatic dispatch remains unchanged.

The 100 BB single-raised tree held 658,058,997 combo-action cells. An
update averaged 939 ms. Even allowing a full ten seconds for training
would fit about ten updates instead of the 144 performed. The 200 BB
single-raised game had 792,765,127 cells and averaged 1.14 seconds
per update. Its 236 updates consumed 95% of solve time. The worker
reported 3,355 MiB of WASM linear memory, with a tracked allocation
peak of 3,344 MiB. These figures exclude Chrome's other memory use.

Changing just the check schedule cannot close this gap. A follow-up
experiment should evaluate errors by betting line after a fixed small
number of updates. In particular, compare predictions under the teacher's
reaches with those under the model's own reaches, then train on the
states where the model's mistakes send it most often. Test that change
on new boards before considering automatic selection.

### How much refinement is needed?

On the same 100 BB single-raised game, the native solver measured the
frozen average at four early checkpoints. Both models saw 621 OOP and
948 IP holdings. Values in the table are NashConv as a percentage of
the starting pot. The target is 0.5.

| Updates | Original learned | History and range |
| ---: | ---: | ---: |
| 4 | 93.1872 | 137.5597 |
| 8 | 95.8729 | 101.8431 |
| 12 | 54.5983 | 62.7499 |
| 24 | 16.6713 | 19.5303 |

At 24 updates the new policy was still 39.1 times the allowed
bound. A pass that stops after a few updates would return an unqualified
strategy. To reproduce these quality checks, build the native binary and
pipe each schedule through it with the same chart game.

```sh
cargo build --release --locked --manifest-path postflop-core/Cargo.toml \
  --features parallel,fit-policy --bin river
for schedule in wide-flop-learned wide-flop-conditioned; do
  gzip -dc data/postflop/expanded-full-range-studies-2026-12-31.json.gz |
    jq --arg schedule "$schedule" '.rows[0] | {game,options,trainingSchedule:$schedule,iterations:24,checkpoints:[4,8,12,24]}' |
    RAYON_NUM_THREADS=4 postflop-core/target/release/river |
    jq '.result.checks[] | [.snapshot.iterations, (.snapshot.quality.attainedPotFraction * 100)]'
done
```
