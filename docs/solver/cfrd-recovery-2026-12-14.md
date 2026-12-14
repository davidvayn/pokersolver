# Checked CFR-D recovery on frozen postflop strategies

**The Ac Jd 7h recovery failure is resolved for this exact game.** Capped
DCFR found an unsafe continuation even though a safe one existed for the
same trunk, counterfactual values (CFVs) and reaches. The replacement passes
the original gates using less memory than dense DCFR. Dense is still much
faster and remains the choice for games that fit.

The [child reuse follow-up](#reusing-identical-river-solves) reduced the
high-card run to 7.29s. The original measurements below describe the solver
before that optimization.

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

## Scaling decision

**Keep this native and defer oversized games.** On these small flops the
memory saving is real. Two of five decomposed flops finished in ten seconds
with reuse. On the small turns dense DCFR also used less memory. The 512-update
setting failed one quality gate. Testing two or three holdings per seat
does not establish viability for arbitrary ranges, deep stacks or recursive
cuts. No browser, public solver, saved strategy or Practice behavior changed.

The next bounded experiment should reduce simplex work. Try reusing a checked
basis on consecutive solves of the same river geometry. Rebuild coefficients
at current reaches, reject any failed primal, dual or counterfactual check,
and measure the cold restart rate, full process latency and peak memory.
Repeat the seven cases including the 512-update miss. Measure the first
qualifying budget separately. Before attempting an oversized game, verify
nested cuts on a small game against an independent complete-policy traversal,
including zero-reach histories, and account for simultaneous parent and child
scratch. Browser execution and full-hand exploitability remain unmeasured.
The [omitted river-size study](river-sizes-2026-12-14.md) separately covers
betting abstraction risk on deeper stacks.
