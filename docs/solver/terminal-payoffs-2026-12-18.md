# Wide terminal payoffs, December 18

[Raw measurements](../../data/postflop/terminal-payoffs-2026-12-18.json)
compare the general postflop solver with `4b3b2e0ef`. A call prices **all
hands of one player** given one opposing reach vector. A 32-hand range can
still have just one live opponent after several betting decisions.

## Native terminal cost

| Hands per seat | Dense showdown, ns before → after | Speedup | Every eighth hand | One live hand | Fold |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 32 | 244 → 144 | 1.69× | 1.64× | 10.91× | 1.10× |
| 64 | 574 → 283 | 2.03× | 1.89× | 12.75× | 1.12× |
| 128 | 1,113 → 983 | 1.13× | 1.14× | 13.19× | 0.92× |
| 512 | 5,511 → 5,095 | 1.08× | 1.26× | 18.18× | 0.91× |
| 1,176 | 12,950 → 11,497 | 1.13× | 1.08× | 19.93× | 0.99× |

The 10× result applies only to the one-live-hand showdown. These synthetic
cases are timed separately. Their frequency in training varies by game and
iteration. Fold medians at 128 and 512 hands were about 9–10%
slower. The fold path still uses general compatible masses. A second
implementation that masked every input during accumulation gave no
consistent improvement.

The baseline already swept sorted strengths in linear time. Three changes
reduce repeated work while retaining exact runouts and blocker handling.

- Precompute rank group boundaries and store each sorted index alongside
  its two cards. Wide ranges can use the general sweep without looking
  up hand ranks on every visit.
- For boards that fit, assign byte indices to opposing reaches and partial
  blocker sums. Replay the same additions in their original order, sharing
  common prefixes. Ties start from zero. Oversized plans fall back to the
  group sweep. Both paths retain direct summation near cancellation.
- If only one opposing hand has positive reach, compute loss, win and tie
  once, then apply the board and private masks. The shortcut requires a
  compatible opponent for every valid row and checks signed zeros. This
  preserves the original rounding and the masses reused by a fold/call pair.

No private-pair payoff matrix is stored. The indexed plan shares the
existing memory allowance. The qualification and DCFR schedules are unchanged.

A separate native differential run compared 14,400 fold/call pairs on
24 boards per range pair, including asymmetric ranges, very small reaches,
negative zero and all-board ties. The serialized f64 outputs had the same
SHA-256 digest on both revisions. The checked-in Rust tests also compare
optimized values and masses bit for bit against the general sweep.

## Browser check


The [December 17 flop](dense-flop-2026-12-17.md) keeps Ac Jd 7h, a 2bb
pot, 100bb behind per seat, the same weighted combinations and the same
betting tree. Standard requires total NashConv at most 0.5% of pot.
Measurements cover fresh foreground workers in isolated headless Chrome
on the ten-core Apple M5. They exclude form parsing and React presentation.

| Series | Hands per seat | Before | After |
| --- | ---: | ---: | ---: |
| Initial median | 32 | 19.73s (4 runs) | 14.35s (3 runs) |
| Later repeat | 32 | 31.89s (1 run) | 22.29s (1 run) |
| Later repeat median | 16 | 17.86s (2 runs) | 17.44s (2 runs) |

The initial median fell 27%. Median training fell from 17.94s to 12.71s
and qualification from 1.65s to 1.47s. The later comparison ran under
different system load. The absolute times varied substantially and the
32-hand reduction was 30% in that pair. Neither size met the ten-second
target in these trials. These are small samples.

The 16- and 32-hand workers reproduced the complete prior snapshots at
608 iterations, including the game and strategy hashes. Total NashConv
was 0.00942639bb and 0.00967901bb respectively. At 32 hands the measured
allocator peak grew from 189,350,364 to 190,498,680 bytes. The existing
356,197,632-byte projection and 512 MiB budget still cover it. Quality
applies only to the configured betting tree.

Submitting the actual forms by keyboard took 18.14s and 24.12s to the
first usable frame at 16 and 32 hands respectively. Both showed the
ten-second warning and matched the worker policy keys. Desktop Check
and mobile Undo returned the expected action history.

Five additional scalar WASM river checks used 32, 64, 128, 512 and
1,176 input combinations per seat. For these checks, append cards 3 and
15 to the flop, use keys `(503 * i + 271 * seat) % 1326` for zero-based
indices and seats, weight each key 0.25, and let validation remove
board conflicts. The largest case therefore has fewer than 1,176 live
combinations per seat. All five qualified and served both requested
views. These are correctness checks only.

## Reproduction

Run the manual Rust benchmark with the same harness in both checkouts.
At the baseline, copy this revision's `src/river/kernel/bench.rs` into
the same directory under `postflop-core` and append
`#[cfg(test)] mod bench;` to `src/river/kernel.rs`.

```sh
cargo test --release --locked --manifest-path postflop-core/Cargo.toml \
  --lib terminal_throughput -- --ignored --nocapture --test-threads=1
```

Each sample is the median of seven loops over 128 prebuilt boards and
both seats. Inputs use deterministic permutations of combo keys, remove
public-card conflicts and keep at least one live opponent. Each timed
loop performs floor(4,194,304 / width) calls. Setup, evaluation of card
strengths and allocation of the input and output buffers are excluded.
The table compares medians of three process runs in the order old, new,
new, old, old, new. Raw timings use nanoseconds per call. This manual
benchmark has no pass/fail timing threshold.

For Chrome, use the [flop reproduction steps](dense-flop-2026-12-17.md#reproduction)
with both builds, reloading the page after switching packages. Run one
worker at a time with the page visible. The 32-hand baseline includes
the first two workers from each of two runs. The third workers are excluded
because a local compile started during each. The `oldRepeat` and `newRepeat`
fields record the later back-to-back comparison.
