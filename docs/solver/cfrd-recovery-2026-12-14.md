# Checked CFR-D recovery on frozen postflop strategies

**The Ac Jd 7h recovery failure is resolved for this exact game.** Capped
DCFR found an unsafe continuation even though a safe one existed for the
same trunk, counterfactual values (CFVs) and reaches. The replacement passes
the original gates using less memory than dense DCFR. Dense is still much
faster and remains the choice for games that fit.

The [child reuse follow-up](#reusing-identical-river-solves) reduced the
high-card run to 7.29s. The [phase-I basis follow-up](#reusing-the-phase-i-basis)
reached 5.71s while preserving the frozen strategy. The original measurements
below describe the solver before those optimizations.

## Reproduce the diagnosis

The [diagnostic evidence](../../data/postflop/recovery-diagnostics-2026-12-14.json)
includes the pre-change baseline at `69b8a6d78`, a rejected numerical attempt
and the independent legacy replay. The [matched study](../../data/postflop/recovery-validation-2026-12-14.json)
records the measurements, method versions, frozen hashes and separate
verdicts. The [original handoff](fast-postflop-recovery-handoff.md) gives the
baseline command. The [follow-up](../../data/postflop/recovery-followup-2026-12-14.json)
checks the final implementation against all seven [frozen inputs](../../data/postflop/recovery-recipes-2026-12-14.ndjson.gz).
They appear in study order. To replay the high-card input without training,
run from the repository root.

```sh
D=$(mktemp -d)
cargo build --release --locked --manifest-path postflop-core/Cargo.toml --features allocation-tracking --example cfrd_recovery
gzip -dc data/postflop/recovery-recipes-2026-12-14.ndjson.gz | sed -n '1p' > "$D/high.json"
for method in dcfr sequence; do
  postflop-core/target/release/examples/cfrd_recovery replay flop-fresh-high "$method" "$D/high.json" --audit > "$D/$method.json"
done
```

For the complete study, run the following serially on macOS using the same
build. The runner uses `/usr/bin/time -l` for maximum resident set size (RSS).
An optional list of case names after the output path selects a subset.
The test suite compares committed evidence with the December 12 results.

```sh
node scripts/postflop/recovery-study.mjs "$D/results.json"
node scripts/postflop/recovery-study.mjs "$D/followup.json" --followup
node scripts/postflop/recovery-study.mjs "$D/reuse.json" --child-reuse
POSTFLOP_RECOVERY_REPLAY=1 node --test scripts/postflop/*.test.mjs
cargo test --release --locked --manifest-path postflop-core/Cargo.toml --features allocation-tracking --all-targets
cargo test --release --locked --manifest-path postflop-core/Cargo.toml --features allocation-tracking,parallel --all-targets
```

## Why the failure changed

The [original recipe](../../data/postflop/sequence-flop-validation-2026-12-12.json)
has a 2bb pot and 2bb stacks, 1bb opens and all-in, zero raises, two weighted
holdings per seat and three compatible private deals. All 512 discounted
trunk updates, best-response protection and pre-river cuts stay fixed. Every
one of the 6,021,120 training children passed the 0.002bb limit without
fallback. Worst training error was 2.664e-15bb. Both DCFR caps stay at 2,048.
The replacement has its own bounded LP budget.

| High-card check | DCFR recovery | Sequence-form recovery | Limit |
| --- | ---: | ---: | ---: |
| Original-game NashConv (bb) | 0.0086666451 | 0.0086845104 | 0.010 |
| Worst gadget error (bb) | 0.0003218575 | 0.0001999017 | 0.0002 |
| Worst per-hand CFV excess (bb) | 0.0002343973 | 0.0001999017 | 0.0002 |
| Gadget misses / individual hands over limit | 4 / 58 | 0 / 0 | 0 / 0 |
| Profile conservation residual (bb) | 8.882e-16 | 0 | 1e-10 |
| NashConv / combined verdict | Pass / fail | Pass / pass | Both pass |

The margin on the worst safety check is only 9.83e-8bb. Total response gain
increased slightly. The improvement is in safety at the cuts. Exploitability
under the half-NashConv convention is 0.00434226bb for this conditional game.
These values say nothing about a full hand from preflop or omitted wagers.

1. [Training](../../postflop-core/examples/support/sequence_training.rs) reuses
   river betting geometry, static LP arrays and exact payoff kernels within one
   game. The retained cache has a 2 MiB budget, 32 geometries and 4,096 payoff
   slots. Reaches, objective coefficients, policy rows and simplex solutions
   are recomputed. Cache retention is one part of total memory. Cached and
   uncached runs produced byte-identical frozen recipes.
2. [Recovery](../../postflop-core/examples/support/recovery.rs) solves for
   each seat separately. One candidate plan spans all 48 public river arrivals.
   Each compatible private deal has 44 legal rivers. Blockers and chance
   weights enter before comparing the protected best response with Take.
   Each excess uses the historical compatible mass denominator, even for a
   hand with zero own reach. Take payouts use actual opposing reach.
3. A small master LP minimizes the largest positive per-hand excess across
   candidate plans. A mixture of response values gives an upper bound because
   best response is convex in realization plans. A fixed protected strategy
   against the other seat's best response gives a lower bound after subtracting
   the weighted Take target and a numerical allowance. The search stops at a
   verified feasible witness. Only a checked lower bound above the gate can
   return infeasible. An exhausted search stays unresolved. Limits are 24
   columns, 128 public nodes per river, 128 sequences per seat and 10,000
   pivots per LP.
4. Extraction mixes own realization weights, then normalizes behavioral rows.
   All-Take is a protected witness in the auxiliary game. Its best response
   still evaluates Follow on every river. The actual game receives only the
   reconstructed player's poker actions from each solve.
5. The [independent evaluator](../../postflop-core/examples/support/recovery_audit.rs)
   enumerates compatible deals, reconstructs joint reaches, checks actual rows,
   and computes each player's best response without seeing the opposing hole
   cards. It shares the game rules and hand evaluator. Both methods reproduced
   the same boundary fingerprint across 245 cuts, 490 gadgets and 104,872
   private strategy rows. The audit checks the combined strategy and reports
   per-hand violations separately from failed seat/cut pairs.

The first replacement stopped on gadget 155 after a numerical rejection.
The checked retry uses one common positive rescaling of the protected reach
or a reversible action reordering. It evaluates the returned policy again at
original weights. Four of 71,904 high-card river solves needed rescaling.
Eight numerical rejections including retries were recorded. No permutation
was needed. The worst observed retry pricing gap was 5.09e-21bb or less.
A numerical rejection cannot certify infeasibility. Extreme weights that
underflow products remain outside this evidence.

## Cost of the high-card game

| Complete process | Wall time | Controlled peak bytes | Peak RSS bytes |
| --- | ---: | ---: | ---: |
| Reproduced legacy baseline | 104.70s | 2,147,507 | 5,865,472 |
| New recovery, uncached training | 93.39s | 2,199,054 | 6,455,296 |
| New recovery, cached training | 58.25s | 2,315,573 | 6,701,056 |
| Dense DCFR | 0.62s | 17,379,279 | 20,414,464 |

One fresh process per configuration. The dense control checks every 16 updates
and never supplies continuation rows. Wall time includes startup and file I/O.
Cached training took 57.02s. Recovery and evaluation took 1.22s. Separate
audited replays took 11.16s for DCFR and 1.35s for the new recovery.
The new training cache retained at most 579,615 bytes. Across the same
117,041,162 pivots, child construction fell from 21.89s to 1.83s and assembly
from 9.33s to 0.88s. Simplex still took 42.51s and extraction 10.48s.
The timing categories are nested within training. These are single native
trials with allocation tracking, unsuitable for browser latency percentiles.

## How far it generalizes

All seven frozen inputs pass the final recovery checks. Six also meet the
whole-game target at 512 trunk updates. The last two rows isolate the effect
of more trunk training on the same raised turn. Times include training and
recovery. RSS uses decimal MB. Each dense timing is for that same game.

| Case | Updates | NashConv bb | Worst CFV excess bb | Combined | CFR-D s | Dense s | Peak RSS MB, CFR-D / dense |
| --- | ---: | ---: | ---: | --- | ---: | ---: | ---: |
| Ac Jd 7h | 512 | 0.008685 | 0.00019990 | Pass | 58.25 | 0.624 | 6.70 / 20.41 |
| Tc Td 5h | 512 | 0.007147 | 0.00012662 | Pass | 53.57 | 0.494 | 6.80 / 20.35 |
| 6c 7d 8h | 512 | 0.000458 | 0.00000002 | Pass | 36.74 | 0.081 | 6.65 / 20.32 |
| 2h 6h Th | 512 | 0.007012 | 0.00017283 | Pass | 60.95 | 0.566 | 6.77 / 20.38 |
| 3c 5s Td, unseen | 512 | 0.006380 | 0.00014189 | Pass | 53.79 | 0.410 | 6.70 / 20.35 |
| Weighted turn | 512 | 0.008419 | 0.00017959 | Pass | 3.53 | 0.016 | 4.70 / 2.97 |
| Weighted turn with raise | 512 | 0.015678 | 0.00019595 | Fail | 5.57 | 0.017 | 5.23 / 2.97 |
| Same with raise | 1,024 | 0.009092 | 0.00014423 | Pass | 10.73 | 0.019 | 5.16 / 3.01 |
| Same with raise | 2,048 | 0.004021 | 0.00019611 | Pass | 20.89 | 0.018 | 5.26 / 3.00 |

The original seven-run study uses recovery v1. It preserves a rejected
61.05s attempt on 2h 6h Th after an Ac turn. The master LP rejected two
small excess vectors. Recovery v2 retries a numerical rejection with the
slack in units of 1/1,024 or 1/65,536 bb. It checks bounds and actual policy
rows in the original units. The monotone rerun needed two master retries
and 62 reversible river action reorders. The full rerun produced identical
frozen bytes to the failed attempt. Its successful v2 time appears above.
The other six original process times are v1 measurements. Separate v2
replays on all six returned identical complete policies, checks and values,
with zero master retries. The final runner uses v2 for new sequence runs.

The weighted cases start on 2c 3d 4h 7s and add KcQc at 0.25 for the first
seat and QcQd at 0.35 for the second. Seven compatible deals remain. Allowing
one raise admits a shove over the 1bb open. Both reconstruction methods
missed 0.010bb at 512 updates on this tree. The DCFR control also improved
with more trunk updates, from 0.014741 to 0.009007 and then 0.003849bb.
The training-child DCFR fallback remained available across the study.
For example, the monotone flop used 21,988 fallbacks. All training errors
remained within 0.002bb. The raising example demonstrates that a safe
continuation alone does not establish low whole-game response gains.

## Reusing identical river solves

The [final measurements](../../data/postflop/recovery-child-reuse-2026-12-14.json)
cover the same seven games and both raised-turn follow-ups. Each result below
is one full native process with a fresh cache. Separate independent replays
checked the strategies. All nine runs reproduced the frozen recipe hashes,
complete strategy fingerprints, profile and response values, safety checks
and qualification decisions exactly. There were zero recovery misses. The
raised turn still misses the NashConv target at 512 updates.

| Case | Updates | Children reused | Process time | Combined |
| --- | ---: | ---: | ---: | --- |
| Ac Jd 7h | 512 | 92.7% | 7.29s | Pass |
| Tc Td 5h | 512 | 83.9% | 12.27s | Pass |
| 6c 7d 8h | 512 | 96.0% | 4.99s | Pass |
| 2h 6h Th | 512 | 82.9% | 16.92s | Pass |
| 3c 5s Td | 512 | 83.5% | 12.50s | Pass |
| Weighted turn | 512 | 72.9% | 0.84s | Pass |
| Weighted turn with raise | 512 | 72.7% | 1.26s | Fail |
| Same with raise | 1,024 | 72.7% | 2.62s | Pass |
| Same with raise | 2,048 | 72.8% | 4.77s | Pass |

On Ac Jd 7h, disabling only result reuse with `--no-child-reuse` took 65.45s
in the same build. Simplex time fell from 47.65s to 2.23s. Peak RSS moved
from 6.39 to 6.78 MB. Of 6,021,120 child visits, 5,578,792 used an accepted
result. The remaining solves used 7,610,426 pivots. The test adds the
109,430,736 avoided pivots back and checks the original count.

The cache stores at most eight checked results per betting geometry, capped
at 64 KiB per geometry within the existing 2 MiB training cache. It compares
the exact bits of both reach vectors and every weighted terminal value before
reuse. Comparing the joint LP alone would lose distinctions for hands with
zero reach. Every public arrival is still accumulated in order. The current
compatible mass and child error gate are checked even on a hit. Failed LPs
and DCFR fallback results are excluded. `lpSuccesses` includes accepted hits,
`childHits` counts reuse, and `lpPivots` counts work actually performed by
successful LPs. This optimization applies only to native training.

## Reusing the phase-I basis

The [three-way study](../../data/postflop/recovery-basis-reuse-2026-12-14.json)
compares the original binary from `a9d0624de`, the updated pivot loop with a
cold start, and the same loop with basis reuse enabled. The native
`cfrd_recovery train` command now uses the last variant by default. Pass
`--no-basis-reuse` for a cold start. All three variants retain the exact
child-result cache. The earlier study commands select cold starts to keep
their pivot accounting comparable.

The original loop indexed the pivot and target rows through the same matrix.
The new loop borrows them as disjoint slices, allowing the compiler to
process adjacent cells efficiently while preserving arithmetic order.

Reusing the previous **final** basis was unsafe as a default. In a pilot
the weighted turn went from 0.008419 to 0.011537 BB of NashConv, above
the 0.010 BB limit. Matching terminal payoffs and nonzero reach masks still
changed the frozen strategies on all three pilot cases. An optimal LP
can admit several policies with different counterfactual values.

The retained **phase-I** basis instead stops before the first entering
column that can contain a terminal payoff. The fixed flow rows determine
every earlier pivot. The variable rows have zero RHS, zero coefficients in
the leading columns and no artificial variables. They cannot win the ratio
test or change the objective during that prefix. The solver verifies those
conditions on each solve, restores the prefix and fills the variable rows
from the current LP. It keeps the same deterministic pivot rule and counts
the prefix against the original 10,000 pivot cap.

Every answer must still pass primal, dual, flow, game-value and per-hand
counterfactual checks. A rejected attempt restarts cold before the existing
DCFR fallback. Templates and scratch count toward the 2 MiB retained cache.
`basisSavedPivots` counts skipped pivots in accepted solves. Add it to
`lpPivots` to recover the cold count for successful LPs. `basisBuildPivots`
records one-time setup separately. Timing includes retries and setup in
the total process duration.

### Results

Each row used three fresh processes on an Apple M5 running macOS 26.5.1,
compiled with Rust 1.97.1 in release mode. Order rotated by case. The table
shows seconds. Total includes startup, training, recipe writing and recovery.
LP time covers training simplex calls. Separate audit replays are excluded.
One observation per variant and case makes small timing differences noisy.

| Case | Updates | Total original | Total cold | Total reuse | LP original | LP cold | LP reuse | NashConv (BB) | All checks |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| flop-fresh-high | 512 | 7.196 | 6.225 | 5.708 | 2.217 | 1.267 | 0.959 | 0.008685 | Pass |
| flop-paired | 512 | 11.908 | 9.219 | 8.506 | 5.260 | 2.894 | 2.183 | 0.007147 | Pass |
| flop-fresh-connected | 512 | 5.040 | 4.540 | 4.468 | 0.885 | 0.585 | 0.423 | 0.000458 | Pass |
| flop-fresh-monotone | 512 | 16.943 | 13.764 | 14.754 | 7.045 | 3.779 | 3.459 | 0.007012 | Pass |
| flop-unseen | 512 | 14.866 | 10.833 | 10.509 | 6.352 | 3.326 | 2.641 | 0.006380 | Pass |
| turn-weighted | 512 | 1.270 | 0.681 | 0.606 | 0.988 | 0.421 | 0.359 | 0.008419 | Pass |
| turn-raise | 512 | 2.071 | 0.857 | 0.660 | 1.631 | 0.538 | 0.386 | 0.015678 | Fail |
| turn-raise | 1024 | 4.502 | 1.532 | 1.527 | 3.711 | 0.994 | 0.942 | 0.009092 | Pass |
| turn-raise | 2048 | 6.518 | 2.325 | 2.883 | 5.541 | 1.618 | 1.935 | 0.004021 | Pass |

All 27 runs reproduced the pinned recipe bytes, complete policy fingerprint,
profile values, both best responses, independent audit, child fallback counts
and verdicts. The 512-update raised turn still misses the 0.010 BB NashConv
gate. It qualifies at the next tested budget of 1,024.

Across the nine cases the original, cold and warm totals were 70.32, 49.98
and 49.62 seconds. Training simplex calls accounted for 33.63, 15.42 and
13.29 seconds respectively. The pivot loop accounts for most of the initial
gain. The additional 13.8% reduction in simplex time with basis reuse produced
only a 0.7% reduction in aggregate elapsed time in this first comparison.
The monotone flop and 2,048-update turn took longer with reuse in this run.

The warm solver accepted 3,803,716 attempts and restarted 31,752 cold
(0.83%). There were 7,767,077 skipped pivots on successful paths and 44
setup pivots. Failed attempts contribute time but do not count as saved
pivots. Maximum retained bytes rose from 602,143 cold to 666,671 warm.
Maximum measured RSS was 7.05 MB original, 7.18 MB cold and 6.77 MB warm.
Allocator peak rose from 2.34 MB cold to 2.40 MB warm.

### Reproduce the comparison

Build an unmodified reference from the previous release, then the current
candidate in the repository root. The source hashes and binary digests
are in the study. The runner uses macOS `time -l` and rejects any policy or
audit mismatch. All processes run serially.

```sh
D=$(mktemp -d)
git archive a9d0624dee675b53abf23a8cd8cff564cfb4d56d postflop-core data/postflop/reference-v1.json | tar -x -C "$D"
cargo build --release --locked --manifest-path "$D/postflop-core/Cargo.toml" --features allocation-tracking --example cfrd_recovery
cargo build --release --locked --manifest-path postflop-core/Cargo.toml --features allocation-tracking --example cfrd_recovery
node scripts/postflop/recovery-study.mjs "$D/basis.json" --basis "$D/postflop-core/target/release/examples/cfrd_recovery"
POSTFLOP_RECOVERY_REPLAY=1 node --test scripts/postflop/*.test.mjs
```

## Scaling decision

The [later training and scaling study](flop-training-2026-12-14.md) brings
all five small flops under ten seconds with the original quality checks.
The additional range and stack tests still favor dense DCFR when it fits.

**Keep this native and defer oversized games.** Three of five small native
flops finished within ten seconds in the three-way study. Two or three
holdings per seat do not establish viability for arbitrary ranges, deep
stacks or recursive cuts. No browser, public solver, saved policy or
Practice behavior changed.

Before attempting an oversized game, verify nested cuts on a small game
against an independent complete-policy traversal, including zero-reach
histories. Account for simultaneous parent and child scratch. Browser
execution and full-hand exploitability remain unmeasured.
The [omitted river-size study](river-sizes-2026-12-14.md) separately covers
betting abstraction risk on deeper stacks.
