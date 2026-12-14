# Step 8 · Lightweight full-hand Practice

Begin after Step 7 when this milestone is authorized. Keep the current artifacts, routing and experimental label pinned.

## Baseline and reproduction

The [active manifest](../../data/practice/full-hand-manifests.json) pins a rake-free
20bb heads-up game with 0.5/1bb blinds and four compressed artifacts totaling
42,853,624 bytes. The [API route](../../app/api/practice/resolve/route.ts) calls
the [native process wrapper](../../lib/server/practice-solver-process.ts), which
passes the manifest grid, DCFR settings and per-street actor flags to
`practice-policy-server`. BB receives two updates on each postflop street, BTN
uses the learned policy, and river safe resolving is disabled. The full-game exploitability gate is deferred.

The [November 17 live audit](live-solver-nash-2026-11-17.md) measured NashConv of
3.31–6.43bb per conditional turn spot on three roots. The full flop sweep was
skipped. In the [matched test](matched-turn-2026-11-17.md), 32 BB turn updates
lowered mean conditional NashConv by 29.2% on those roots and 26.6% on three
fresh boards. Median native cold-turn time rose from 3.158s to 8.332s and from
3.191s to 11.317s, respectively, excluding model load and entry-belief reconstruction.
The two-update bilateral arm worsened all three original scores.

From the repository root, verify artifacts and locate the native test executable.

```sh
npm run practice:verify-resolver-artifacts
cargo test --release --manifest-path preflop-solver/Cargo.toml --lib --no-run
python3 preflop-solver/neural/run_live_nash_benchmark.py --help
python3 preflop-solver/neural/run_matched_turn.py --help
```

Pass the test executable printed by Cargo as `--binary`. The matched runner
also needs `--original` pointing to completed live-turn receipts and a new `--output` directory.
Verify prior receipt identities using the ignored `neural/runs/` paths documented in both reports.

## Owners and gates

- **A · Teacher data.** Use the [exact postflop core](../../postflop-core/README.md)
  for joint turn–river teachers that fit. Pin the Practice action grid, complete public
  histories and exact compatible reaches. Verify both response gains before using a
  teacher. Include authentic and off-policy ranges, and group suit-equivalent boards
  and related action histories into the same training or holdout split.
- **B · Independent evaluation.** Use the [frozen-policy adapter](../../preflop-solver/src/blueprint/neural/live_nash_benchmark.rs)
  for conditional checks. Match `full-game-lbr` and `neural-certificate` to the same
  served policy. Use LBR to find leaks and calibrate the upper bound on known small games.
  Freeze opponent beliefs and score actual terminal payoffs. Report both gains, their sum
  as NashConv, and half as rake-free exploitability. Keep conditional bb/spot separate from bb/hand.
- **C · Matched profiling.** Extend the matched runner to compare 2, 8, 16 and 32 BB
  turn updates with routing fixed. Test bilateral changes separately. Record cold and
  warm decision latency, model bytes, peak process memory, coverage and action-EV uncertainty.
- **Lead · Comparison.** After teacher and evaluator validation, compare an unassisted
  solve, the compact policy alone, and the same policy as a bounded DCFR warm start
  under equal time and memory budgets. Pin independent seeds and score the exact
  exported runtime. Require independent preflop-to-terminal evidence and a passing
  full-hand upper bound before a low-exploitability claim. Record a retain, reject or
  investigate decision and obtain separate authorization before release.
