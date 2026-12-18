# Wider browser flops and native simplex, December 16

[Measurements and independent checks](../../data/postflop/wide-simplex-2026-12-16.json)
extend the [eight-hand study](dense-recovery-2026-12-15.md). The browser
uses dense DCFR. The simplex optimization runs only in the native CFR-D
research executable. Neither experiment changes the app's defaults.

The [December 17 follow-up](dense-flop-2026-12-17.md) repeats the browser
measurements with optimized traversal and ten compute lanes.

## Browser WASM at 100bb behind

The [fixtures](../../postflop-core/examples/support/scale_fixtures.rs) extend
the same weighted ranges on Ac Jd 7h. Each hand is an exact two-card combo.
The 2bb pot has a fixed 1bb bet and all-in where legal on each street, with
no raises. Standard requires total NashConv (the sum of both best-response
gains) at most 0.010bb, or 0.5% of pot. This bounds deviations within the
specified game only. It does not measure the cost of omitted betting sizes.

| Combos per seat | Compatible deals | Worker results (s) | Median (s) | Form to frame (s) | NashConv / pot |
| ---: | ---: | --- | ---: | ---: | ---: |
| 16 | 235 | 14.25, 14.63, 17.09 | 14.63 | 15.41 | 0.4713% |
| 32 | 943 | 25.67, 27.35, 28.87 | 27.35 | 29.63 | 0.4840% |

All six workers and both app submissions missed ten seconds. These are
exploratory samples, with three worker trials and one separate form submission
per width. They do not establish a tail latency or general range limit.
Both forms displayed the ten-second warning. No worker took more than 0.19ms
to return the first Check view or 0.08ms on repeat, excluding rendering.

Eight-lane native snapshots matched the workers, including strategy keys and
both best responses. At 576 updates the native results still missed Standard
(0.5105% and 0.5330%). At 608 both passed. Median training alone took 11.61s
and 21.64s. Median qualification took another 2.90s and 5.56s. The next
browser experiment should target the cost per traversal and measure both
phases separately while preserving the same stopping schedule.

### Reproducing the browser pilot

On an Apple M5 with ten hardware threads, use the development server and
an isolated foreground headless Chrome tab (159 here) at /solver. Warm the
app and assets. Keep the page cross-origin isolated. Build the release
executables as below and export the games with the example's fixture command.

```sh
cargo build --locked --release --manifest-path postflop-core/Cargo.toml \
  --features allocation-tracking,parallel --bin river --example cfrd_recovery
exe=postflop-core/target/release/examples/cfrd_recovery
for n in 16 32; do
  "$exe" fixture "flop-scale-high-r${n}-d100" > "/tmp/game-$n.json"
done
```

Load [the worker harness](../../scripts/postflop/browser-benchmark.js) in
that tab. Supply the postflop worker URL observed in the app and the two
exported objects as `game16` and `game32`. The order is intentional.

```js
const pair = [16, 32].map((n, i) => ({
  id: `flop-scale-high-r${n}-d100`, game: [game16, game32][i],
}));
const options = { targetPotFraction: 0.005, memoryBudgetBytes: 536870912 };
await postflopBrowserBenchmark({
  workerUrl, fixtures: [...pair, ...pair, ...pair], options,
  navigation: true, limitMs: 240000,
});
```

Read `postflopBenchmarkReport.results` in order. Each entry starts a new
worker and stops the clock at qualified delivery. For each game, separately
submit the same configuration through the form with Enter and read the app's
usable-frame timer. For parity, run `RAYON_NUM_THREADS=7 postflop-core/target/release/river`
with JSON input `{game, options, iterations: 608, checkpoints: [576, 608]}`
using the same objects. The caller participates alongside the seven threads.

## Native river subproblems

The four-hand high flop uses **2bb behind**. It is the previously audited
recovery benchmark. Cached phase-I bases can encounter long degenerate paths.
A speculative solve now spends at most 256 pivots including the saved prefix.
A failure restarts from the original constraints with the full 10,000-pivot
budget. The primal, dual, child, recovery and root checks remain in force.
No partial tableau is accepted. Cold attempts can still fail and use the
existing checked fallback.

The 2 MiB cache now grows each payoff class's exact result buffer on demand.
Later payoff tables can reclaim those buffers before giving up. Betting
geometries retain first priority. Cached values still require bit-identical
reach inputs and a fresh child error check.

| One serial run per build, 768 trunk updates | Baseline | Updated | Reduction |
| --- | ---: | ---: | ---: |
| Simplex during training | 165.63s | 101.75s | 38.6% |
| Total training | 175.69s | 110.30s | 37.2% |
| Process including recovery and audit | 204.94s | 140.95s | 31.2% |
| Payoff cache misses | 324,336 | 296 | 99.9% |

Both processes ran on AC power with no competing benchmark. These timings
compare the two changes together and include normal machine variation.
Recovery and evaluation took 29.23s before and 30.64s after. Simplex remains
the largest component. Exact child hits rose from 6,090,291 to 6,141,135
across 9,031,680 visits. Both runs had 32,646 LP fallbacks and zero child
limit hits. Adding accepted pivots to those saved by both caches gives the
same 433,197,127 cold-equivalent pivots. This count excludes work abandoned
during failed attempts, where the new budget saves time.

Both runs reproduced the frozen recipe and independent policy fingerprint.
Total NashConv was 0.006651bb (0.3325% of pot). All 245 cuts and 490 gadgets
passed. The worst protected-hand excess was 0.00019966bb against a 0.0002bb
limit. The archived 512-update replay still failed root quality (0.5168%).
The nine [earlier controls](../../data/postflop/recovery-child-reuse-2026-12-14.json)
retained their recipes and verdicts.

### Reproducing the comparison

Build the release example with the flags above at baseline `4f6ddcb2d`
and at this revision. Save separate executables, then time each serially.
Use separate recipe paths for comparison.

```sh
"$exe" train flop-scale-high-r4 sequence /tmp/high-768.recipe --flop-updates=768 --audit
shasum -a 256 /tmp/high-768.recipe
"$exe" train flop-scale-high-r4 sequence /tmp/high-512.recipe --audit
"$exe" replay flop-scale-high-r4 sequence /tmp/high-512.recipe --audit
POSTFLOP_RECOVERY_REPLAY=1 node --test scripts/postflop/*.test.mjs
```

The 512-update measurement used the existing frozen recipe. Regenerating
it is only necessary when that file is unavailable. The Node tests check
the recorded measurements against prior audits and exercise a small live
replay. They do not time a new wide solve or enforce a speed threshold.
