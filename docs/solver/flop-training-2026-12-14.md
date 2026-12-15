# Native flop training and recovery

The [December 15 follow-up](dense-recovery-2026-12-15.md) measures the
eight-hand 100bb flop in Chrome, revisits cache pressure and resolves the
four-hand river LP failure reported below.

The five archived flops reached the **0.5% of pot total NashConv** target
in all 15 fresh processes on an Apple M5. Each used two exact holdings per
seat, three compatible private deals, a 2bb pot, 2bb behind, a fixed 1bb bet
and a shove where legal, without raises. Each evaluated both players' best
responses in that game. These measurements do not cover bets outside the
menu, browser startup or navigation.

| Flop | Previous median | New median | Slowest new run | NashConv / pot |
| --- | ---: | ---: | ---: | ---: |
| High | — | 1.71s | 1.79s | 0.434% |
| Paired | — | 2.03s | 2.05s | 0.357% |
| Connected | — | 1.24s | 1.28s | 0.023% |
| Monotone | 12.32s | 4.42s | 4.82s | 0.351% |
| Unseen | 9.56s | 2.80s | 2.98s | 0.319% |

The [serial measurements](../../data/postflop/flop-training-2026-12-14.json)
include process startup, 512 discounted trunk updates, serialization, saving
and recovery. For the two previously slow flops the study alternated the old
and new release binaries, three runs each. Other rows have three new runs
only. The slowest observed run is a sample maximum. Timing is machine and
load dependent. Peak RSS across the new flop runs was under 7 MiB.

## What changed

- Each ordered board maps to a vector of blocked, win, tie or loss outcomes
  over private pairs. Within one game and betting state that vector determines
  the full weighted terminal payoffs, including folds. Public histories stay
  separate. A cache hit requires both complete reach vectors to match bit for
  bit and a fresh check of the per-hand error bound. Only accepted LP results
  enter the cache. The retained cache budget is 2 MiB.
- Policy extraction now patches both players' zero-reach actions and computes
  profile and best-response values in one traversal. A reference test compares
  the resulting rows and values with separate passes. Simplex uses contiguous
  rows while retaining the original pivot order and primal and dual checks.
- The training traversal reuses the chance state and keeps common policy rows
  and action values on the stack. Wider rows use dynamic storage.

On the monotone flop the new solver reused 5,538,735 of 6,021,120 visits.
It still ran the same 21,988 fallback solves. Every run matched the archived
recipe SHA-256, quality, fallback count and full cold pivot count. A separate
audit replay of each distinct recipe matched the archived strategy fingerprint,
response values, safety checks and verdict. The four turn controls include
the expected raised-turn failure at 512 updates and passes at 1,024 and 2,048.
The [recovery study](cfrd-recovery-2026-12-14.md) describes the independent
audit and the 0.002bb child and 0.0002bb recovery limits.

## Reproduce on macOS

Save the baseline binary from revision `480325a34` before rebuilding the
candidate. Run the following build in each checkout. The benchmark runs
serially and uses macOS `/usr/bin/time -l` for peak RSS.

```sh
cargo build --release --locked --manifest-path postflop-core/Cargo.toml \
  --features allocation-tracking --example cfrd_recovery
# Baseline checkout only
cp postflop-core/target/release/examples/cfrd_recovery /tmp/cfrd-before
# Candidate checkout after building
node scripts/postflop/flop-training-study.mjs /tmp/flop-training.json /tmp/cfrd-before
node --test scripts/postflop/flop-training-study.test.mjs
```

## Larger ranges and deeper stacks

**Prefer dense DCFR for games that fit the memory plan.** The 512-update
decomposed configuration passed the two original controls and failed to
qualify on all eight larger games tested. The fast two-hand results give
no guarantee at other stack depths or range widths.

### Dense DCFR

Times include process startup, the solve and the final full best-response
check. NashConv is the sum of both response gains divided by the starting
pot. Values above 0.5% fail. The parallel build uses four chance lanes on
eligible branches with at least eight hands and eight public children.
With smaller ranges it still executes a serial traversal. Small differences
between those builds should not guide thread selection.

| Flop | Hands per seat | BB behind | Serial time | Serial NashConv | Parallel build time | Parallel NashConv |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| High | 2 | 2 | 0.63s | 0.428% | 0.83s | 0.428% |
| Monotone | 2 | 2 | 0.59s | 0.328% | 0.72s | 0.328% |
| High | 3 | 2 | 0.82s | 0.468% | 1.16s | 0.468% |
| High | 4 | 2 | 0.97s | 0.417% | 1.00s | 0.417% |
| High | 2 | 20 | 3.01s | 0.457% | 3.66s | 0.457% |
| High | 2 | 100 | 7.44s | 0.494% | 8.56s | 0.494% |
| High | 4 | 20 | 4.40s | 0.454% | 5.05s | 0.454% |
| Monotone | 4 | 20 | 4.33s | 0.433% | 5.37s | 0.433% |
| High | 8 | 2 | 1.69s | 0.376% | 0.84s | 0.376% |
| High | 8 | 100 | 23.84s | 0.494% | 15.85s | 0.494% |
| High | 32 | 2 | 4.60s | 0.441% | 2.91s | 0.441% |
| High | 32 | 100 | 90.55s | 0.533% (miss) | 57.48s | 0.484% |
| High | 64 | 100 | 91.30s | 1.308% (miss) | 90.10s | 0.533% (miss) |

A separate four-lane rerun of the 64-hand, 100bb game used a 180s allowance
and passed at 576 iterations in **66.02s** with **0.485%** NashConv. The
initial 90s run stopped at 544 iterations. Both used the same executable
and target. Timing varied enough that the larger allowance alone cannot
explain this result. Peak RSS on the first four-lane attempt was 328 MiB.
The 32-hand, 100bb game passed at 608 iterations on four lanes, versus
576 iterations at the serial cutoff. All 11 matching iteration counts
produced identical dense strategy hashes and response values.

### Decomposed CFR-D

| Flop | Hands per seat | BB behind | Time | Outcome |
| --- | ---: | ---: | ---: | --- |
| High | 3 | 2 | 6.59s | 1.297% NashConv |
| High | 4 | 2 | 120.38s | 500 of 512 updates |
| High, retry | 4 | 2 | 144.44s | 512 updates, river LP exhausted its recovery budget |
| High | 2 | 20 | 3.92s | 1.649% NashConv |
| High | 2 | 100 | 4.66s | 1.693% NashConv and 26 child error violations |
| High | 4 | 20 | 122.80s | 53 updates and 20 child error violations |
| Monotone | 4 | 20 | 135.23s | 80 updates and 4 child error violations |
| High | 8 | 2 | 56.09s | 10 updates |
| High | 8 | 100 | 45.01s | Hard process timeout |

The 4-hand shallow retry passed the training checks, then failed in
reconstruction after check-check, 2h, check-check on the 2c river. The
independent replay reproduced the same failure. No root quality is available
for that row. Investigate this bounded river LP before raising update budgets.

The 4-hand, 20bb high flop filled the 2 MiB cache and recorded 498,626
geometry misses across 1,121,904 visits. The 8-hand shallow case had just
two geometry misses, yet spent 54.26s of 56.09s in simplex. Reserve room for
the reusable tree and LP structures before caching individual results, then
profile repeated pivot failures independently of cache misses. Preserve a
cold comparison and both response checks for any new solver path.

### Interpretation and reproduction

All rows use the same 2bb starting pot and 1bb fixed opening bet plus an
all-in where legal, without raises. Increasing the stack also changes the
shove size and which lines reach later streets. The first eight holdings
extend the original weighted ranges, with 3, 6, 13 and 56 compatible deals
at widths 2, 3, 4 and 8. For wider dense controls, a deterministic permutation
adds board-compatible holdings of weight 0.25. See the [exact inputs](../../postflop-core/examples/support/scale_fixtures.rs).
These are synthetic scaling probes. A pass only covers this exact betting
tree. [Omitting river sizes](river-sizes-2026-12-14.md) can add material
exploitability in a larger game.

Each cell in the [scale study](../../data/postflop/flop-scale-2026-12-14.json)
is a fresh native release process on the same Apple M5. Timing samples are
single observations. Dense DCFR checks the complete strategy every 16
iterations with a 2,000,000,000 byte planning limit and a 90s soft time
limit. Four lanes use the coordinator plus three Rayon threads. At matching
iteration counts the study requires identical policy hashes and quality.
The dense check measures both best responses. The separate reconstruction
audit only applies to CFR-D.

CFR-D accepts at most eight holdings per seat. Its training budget was 120s
through four holdings and 45s for eight. The ordinary training cutoff occurs
between full updates. Recovery and saving follow a completed 512-update
trunk. A separate replay audits every completed recipe. The 8-hand, 100bb
case ran over five minutes without returning from a soft cutoff, so the
runner now enforces a 45s process deadline there. That row has no update
count or RSS. A timeout never qualifies. The optional retry keeps the first
sample and starts near-complete trunks from scratch with twice the budget.

Run from the repository root on macOS, with no other performance jobs.
The serial evidence is saved after each case. Use `--resume` with the same
binary if interrupted after dense measurements finish.

```sh
cargo build --release --locked --manifest-path postflop-core/Cargo.toml \
  --features allocation-tracking --example cfrd_recovery
node scripts/postflop/flop-scale-study.mjs /tmp/flop-scale.json
node scripts/postflop/flop-scale-study.mjs /tmp/flop-scale.json --retry
cargo build --release --locked --manifest-path postflop-core/Cargo.toml \
  --features allocation-tracking,parallel --example cfrd_recovery
node scripts/postflop/flop-scale-study.mjs /tmp/flop-scale.json --parallel
node scripts/postflop/flop-scale-study.mjs /tmp/flop-scale.json --extend
node --test scripts/postflop/flop-scale-study.test.mjs
```
