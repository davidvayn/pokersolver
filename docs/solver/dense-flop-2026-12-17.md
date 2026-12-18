# Dense DCFR in Chrome, December 17

[Worker and form samples](../../data/postflop/dense-flop-2026-12-17.json)
repeat the [December 16 games](wide-simplex-2026-12-16.md) with the same
weighted private combinations on Ac Jd 7h, a 2bb pot and 100bb behind each
seat. All legal future cards and ordered public histories remain distinct.
The menu allows a 1bb bet and all-in where legal, with no raises. Standard
requires total NashConv of at most 0.010bb. Quality applies to this specific
betting tree. The measurements give no bound on omitted sizes or other ranges.

## Fresh worker to qualified delivery

| Hands per seat | Compatible deals | n | Previous median | Median | p90 | Slowest | Within 10s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 16 | 235 | 30 | 14.63s | 7.80s | 9.76s | 9.97s | 30/30 |
| 32 | 943 | 3 | 27.35s | 25.26s | — | 25.45s | 0/3 |

The 16-hand game met the empirical target on this Mac. The 95% Wilson
interval for 30/30 is 88.6–100%. The 32-hand game remains a pilot, with
training alone taking a median 23.05s. Its three results were 24.86s,
25.26s and 25.45s. The first Check view arrived within 0.22ms and a repeat
within 0.09ms across both sizes, excluding rendering.

Median training and qualification for 16 hands fell from 11.61s and 2.90s
to 6.96s and 0.74s. Compared with the prior three-trial medians, overall
delivery time fell 46.7% for 16 hands and 7.7% for 32. The old series used
eight lanes. One additional eight-lane baseline on this date took 14.11s
for 16 hands. The new measurements combine traversal changes, ten lanes
and cheaper intermediate checks. Individual contributions cannot be
inferred from the overall difference.

**Full app.** Three separate keyboard submissions took 7.37s, 7.71s and
7.77s from submission to first usable frame for 16 hands. The 32-hand
submission took 21.23s and displayed the ten-second warning. The page was
reloaded after a live development update left the old client rejecting
the new lane count. The table measures fresh workers independently of
the form. These small UI samples do not establish an app p90.

**Conditions.** Apple M5, ten hardware threads, isolated headless Chrome
159, cross-origin isolated development build, warmed assets, one foreground
worker at a time. All 30 trials for 16 hands ran first, then the three
32-hand trials. The Mac started on battery and reported AC by trial 26.
No system thermal warning was recorded. The final ten 16-hand runs were
slower than the first ten. The table uses nearest ranks and retains every
trial. No performance claim extends to other devices, cold downloads or
arbitrary games.

## Correctness

Both sizes stopped at 608 alternating DCFR updates, with identical game and
strategy keys, both profile values and both best responses to the previous
native and WASM snapshots. The larger scratch pool changes the working-memory
projection. The requested budget stayed at 512 MiB. At 576 updates both
reference games were still above the quality limit.

| Hands per seat | OOP gain (bb) | IP gain (bb) | NashConv (bb) | NashConv / pot | Exploitability (bb) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 16 | 0.005887 | 0.003539 | 0.009426 | 0.4713% | 0.004713 |
| 32 | 0.006293 | 0.003386 | 0.009679 | 0.4840% | 0.004840 |

Fresh native runs with nine Rayon helpers reproduced the complete ten-lane
snapshots. Additional 15 vs 13 and 8 vs 8 browser controls matched native
results, including the odd-width scalar remainder and the eight-lane path.

## Changes

- The coordinator and helpers take independent turn branches as they
  finish. Each job owns its disjoint regret, average and output slices.
  The parent sums results in public-card order. The planner can use ten
  lanes for flops projecting at least four million action cells on devices
  reporting ten or more hardware threads. It tries eight and four lanes
  before falling back to serial execution if the scratch budget is tight.
- The threaded WASM build uses SIMD128 for binary normalization and pairs
  of private hands at two- and three-action decisions. It keeps f64 division
  and each hand's original addition order. Odd tails use scalar updates.
  Devices without SIMD or shared memory retain the scalar package.
- The most common action counts reuse child reaches in existing scratch
  buffers. At an own final fold/call decision, both actions face the same
  opponent reach. The solver uses the compatible mass from the showdown
  calculation for the fold. Range supports up to 16 per seat can use
  precomputed blocker indices when each opposing card occurs at most
  twice. Denser overlaps and larger supports use the general strength sweep.
- Each quality checkpoint still evaluates both responses, checks payoffs
  and validates every normalized policy row. Only a successful checkpoint
  hashes the policy and permits navigation. Calling the separate full
  `check()` API still hashes every snapshot. The interactive tolerances,
  check schedule and ten-second warning are unchanged.

## Reproduction

Use the [same setup and fixture export](wide-simplex-2026-12-16.md#reproducing-the-browser-pilot)
after running `npm run build:postflop-core:threaded`. The worker harness
runs one case at a time on the foreground solver page. Save
`postflopBenchmarkReport` after each series, before starting the next.

```js
await postflopBrowserBenchmark({
  workerUrl, fixtures: [pair[0]], options, repeats: 30, navigation: true, limitMs: 120000,
});
// Save the 16-hand report here.
await postflopBrowserBenchmark({
  workerUrl, fixtures: [pair[1]], options, repeats: 3, navigation: true, limitMs: 120000,
});
```

Submit each game separately through the UI to measure the first usable frame.
Run `npm run test:postflop-core` for native and WASM checks, and
`node --test scripts/postflop/dense-flop.test.mjs` to validate the recorded
samples against earlier snapshots. Latency varies with machine load and is
not a unit-test assertion.
