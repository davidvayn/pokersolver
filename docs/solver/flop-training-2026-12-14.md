# Native flop training and recovery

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
