# Dense flop timing and river recovery, December 15

[Recorded samples, controls and audits](../../data/postflop/dense-recovery-2026-12-15.json)
follow the [December 14 scale study](flop-training-2026-12-14.md). The dense
solver is the browser path. The LP cache and river recovery are native CFR-D
experiments.

The [December 16 follow-up](wide-simplex-2026-12-16.md) measures 16 and
32 combos per seat in the browser and revisits native simplex time.

## Eight holdings per seat, 100bb behind

The [high flop fixture](../../postflop-core/examples/support/scale_fixtures.rs)
uses Ac Jd 7h, 56 compatible private deals, a 2bb pot, a 1bb bet plus all-in
where legal, and zero raises on all streets. Both best responses use the full
configured tree and exact remaining cards. Standard requires **total NashConv
at most 0.010bb**. These results apply only to this weighted game. They give
no bound on the [cost of missing sizes](river-sizes-2026-12-14.md), other
textures, larger ranges or slower devices.

| Measurement | n | p50 | p90 | Slowest | Within 10s |
| --- | ---: | ---: | ---: | ---: | ---: |
| Native four lanes, previous | 3 | 10.10s | — | 10.91s | 1/3 |
| Native four lanes, updated | 3 | 6.41s | — | 6.58s | 3/3 |
| Chrome eight lanes, new worker to delivery | 30 | 7.98s | 9.27s | 9.51s | 30/30 |
| Chrome eight lanes, form to usable frame | 30 | 7.69s | 8.47s | 9.48s | 30/30 |

The native median fell 36.6%. Browser p50 and p90 use nearest ranks.
Chrome 159 ran headless on battery with 10 reported hardware threads and
no recorded thermal warning. The app and WASM assets were warm in the
development build. Workers ran serially in a visible tab with no overlapping
timing jobs. Each app trial started a fresh solve by pressing Enter on the
configured form. The app timer covers parsing through the first usable
result frame, reported to 0.01s. Each trial displayed the same game and
strategy hashes. These are separate series with varying machine load.

On the updated WASM the first five four-lane solves took 10.61–11.94s.
The pilot stopped early because even 25 more successes could not reach
the planned 90% threshold. Three eight-lane pilot runs (7.48–8.47s) are
also separate from the final series. The final worker sample had zero
failures. A 95% Wilson interval for 30/30 is 88.65–100%, so these samples
do not establish a population guarantee. Worker navigation p90 for Check
was 0.195ms on first read and 0.080ms on repeat, excluding rendering.
Peak tracked allocation was 66.4 MiB and WASM linear memory 68.75 MiB,
excluding host and browser memory. A scalar two-hand high flop matched the
archived native decision and response values at 64 updates.

The native rows alternate release executables against the previous revision
on the same Apple M5, three fresh processes each, including startup. Their
560-update strategies, both best responses and quality match the archived
snapshot exactly (0.494495% of pot). Native checks every 16 updates. The
browser's existing schedule stops at 576 (0.473367%, exploitability
0.004734bb). The original browser probe and all subsequent qualified workers
returned the same strategy hash and quality. The original probe ran in the
background and serves only as a correctness control.

The final walk updates each row before discounting it and discounts skipped
subtrees with zero reach on both sides. Each chance action shares the parent
reach division. Two- and three-action nodes use fixed-size row operations.
For at most eight hands on each side, when the opponent's valid combos have
disjoint cards, the terminal sweep can precompute blocker indices and rank
boundaries. It retains the original summation order and tiny-mass fallback.
Other supports continue to use the general sweep.

On eligible flops, the worker considers eight lanes at two million action
cells, instead of five million. The turn threshold stays at five million.
This requires isolated shared memory, at least eight hardware threads,
at least eight private rows and a fitting projection. Four lanes and serial
remain the fallbacks. No ranges, actions, quality gates or memory limits
change. The final fixture has 2,387,392 cells.

## Native decomposition

A newly encountered betting shape can now reclaim storage from individual
checked solutions first and then from reconstructible terminal weights.
On both high and monotone four-hand 20bb probes, geometry misses fell from
9,410 to 3 per 21,168 visits. Each run deliberately stops at a training time
limit after one complete update. These are cache probes only. Reconstructed
cold pivot counts, child errors, LP successes and fallbacks matched within
each pair. Peak retained cache storage stayed below 2 MiB.

The archived four-hand, 2bb-behind failure after check-check, 2h, check-check,
2c hit the 10,000-pivot cap. Dimension limits still fail immediately. A
bounded cold retry can use the most negative reduced cost with a two-pass
Harris ratio test. Equivalent rescalings and action permutations must also
pass the original-reach pricing and response checks. Neither the per-attempt
cap nor the error tolerance increased.

| Four-hand high flop | Total NashConv / pot | Worst protected excess | Result |
| --- | ---: | ---: | --- |
| Original 512-update recipe | 0.516832% | 0.000198895bb | Recovery passed, root rejected |
| Separate 768-update training run | 0.332535% | 0.000199655bb | Passed |

Each audit checked 245 cuts, 490 gadgets and 1,880 protected hands. Both
satisfied the 0.0002bb safety bound without an exhausted retry. The longer
run took 201.83s including audit, with 162.33s in training simplex. The
experimental update override leaves the 512-update default intact. All
nine earlier controls retained their recipe hashes, audited policies and
verdicts, including the rejected 512-update raised turn.

## Reproduce

Build both native revisions separately with the same toolchain. Set
`BASELINE` to the absolute path of the executable built at `bfcb64123`
with the same flags. Run timed jobs serially on macOS. Alternate the dense
pair three times, reversing the order for the middle pair. The previous
executable saves the 512-update recipe before its recovery fails.

```sh
cargo build --release --locked --manifest-path postflop-core/Cargo.toml \
  --example cfrd_recovery --features allocation-tracking,parallel
bin=postflop-core/target/release/examples/cfrd_recovery
dir=$(mktemp -d)
for exe in "${BASELINE:?set the original executable path}" "$bin"; do
  RAYON_NUM_THREADS=3 /usr/bin/time -l "$exe" dense flop-scale-high-r8-d100
  for spot in flop-scale-high-r4-d20 flop-scale-monotone-r4-d20; do
    "$exe" train "$spot" sequence "$dir/probe" --budget-ms=100
  done
done
"$BASELINE" train flop-scale-high-r4 sequence "$dir/original"
"$bin" replay flop-scale-high-r4 sequence "$dir/original" --audit
"$bin" train flop-scale-high-r4 sequence "$dir/longer" --flop-updates=768 --audit
"$bin" fixture flop-scale-high-r8-d100 > "$dir/eight.json"
```

For the browser study, regenerate both packages with
`npm run build:postflop-core:threaded`, start `npm run dev`, and open
`/solver` in a fresh isolated headless Chrome profile. Use the app's
postflop worker URL from the preview request and the exported game above
in [browser-benchmark.js](../../scripts/postflop/browser-benchmark.js).
Run `postflopBrowserBenchmark` with one fixture, 30 repeats, navigation
enabled, a 150,000ms trial limit, targetPotFraction 0.005 and a 536,870,912
byte budget. Keep the tab in the foreground and collect
`postflopBenchmarkReport` and `postflopBrowserSummary()`.

For the separate form series, choose Flop, Custom, Standard and 512 MiB.
Use the board, pot and stacks above. Set every bet field to `1bb`, leave
the raise fields empty, enable all-in and set maximum raises to zero.

```text
OOP  AsAh:0.6,8d8c:0.4,KhQh:0.55,JcTc:0.35,7d7c:0.3,Ad5d:0.25,9h8h:0.2,Qc9c:0.15
IP   AsKs:0.55,KhKd:0.45,QhJh:0.5,JsTs:0.4,AdJc:0.3,9h8s:0.25,8c7c:0.2,6s5s:0.1
```

Submit from the root and read the application timer under Quality, runtime
and assumptions. Check both hashes against the worker result. Reopen Configure
game and submit again with the same inputs until there are 30 trials.
