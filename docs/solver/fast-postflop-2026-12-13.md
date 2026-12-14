# Smaller postflop menus and faster first actions

December 13, 2026 · [measurement summary](../../data/postflop/fast-menus-2026-12-13.json) · [raw JSON, gzip](../../data/postflop/fast-menus-2026-12-13.raw.json.gz)

## Choosing a study

Custom remains the default. Use it when a particular continuation matters, especially with large stacks relative to the pot. For an unopened flop or turn where speed matters, try **Opening sizes + pot raise**. The opt-in teaching example uses three weighted combos per seat, a 6bb pot, 13bb stacks and opens of 33%, 75%, 125% and all-in. Try the 1.98bb bet to see both a pot raise to 11.94bb and a 13bb shove. The previous 10bb example is still available. The preview shows the legal chip targets and working-memory estimate. Check that the sizes you want actually survive stack caps. Changing the menu requires a fresh solve. A retained line is checked against the new policy and stops at the first unavailable event.

| Menu | First street | Later streets |
| --- | --- | --- |
| Custom (`original`) | As entered | As entered |
| Full starting street (`wide`) | Both players’ configured sizes and raise rules | 75% opening, all-in raises only |
| Opening sizes only (`root`) | First actor’s opens, then 75% after check, all-in raises only | Same as wide |
| Opening sizes + pot raise (`raise`) | Like root with a pot-after-call raise available | Same as wide |

All-in remains subject to the configured setting. Root and raise cap raises at one per street or the existing lower limit. The solver handles minimums, reopening and duplicate capped targets. River-only and short facing-bet cases keep Custom. If a preset could alter current responses or discard existing raises, the editor keeps Custom and explains why. The exact ranges, blockers, cards, public wagers and legal runouts are preserved. The sizing grids are the only abstraction introduced here.

Quick requests 2% NashConv and Standard requests 0.5%. Each threshold applies to the selected game. Qualification uses the probabilities actually served. The clock never changes a user's target. A solve that takes over ten seconds continues with a warning and a Cancel control. A tree that exceeds the selected memory budget requires an explicit configuration change.

## What the audit measures

Each seat’s gain is its best-response payoff minus its payoff under the frozen profile. NashConv sums both gains. In this rake-free constant-sum game exploitability is half that sum. All bb values are per configured spot. Percentages use the starting pot. Comparisons of omitted sizes are separate from the convergence test.

The [independent native traversal](../../postflop-core/examples/support/menu_response.rs) shares hand rankings and state transitions with production. It replays exact wagers and public cards, computes payoffs for compatible pairs, and integrates opposing hands and future cards before maximizing each earlier action. Own reach never gates a response. Tests cover ties, card removal, zero-own-reach histories, hidden cards, 44 river arrivals, unchanged menus and a constructed omitted bluff worth 10bb against a fold and 0bb against a call.

The common tree unions configured sizes with the largest raise cap. This can introduce cross-grid combinations. Shared rows are copied by public history and actual wager target, assigning zero to additional actions. After the first omitted action, both players use pre-frozen rows from the common control. A second extension always checks or calls where possible. Neither extension conditions on an attacker's private cards. The audit verifies unchanged profile and restricted response values before measuring the larger response set. Both extensions are diagnostics. No unrestricted-game bound follows.

## Navigation and memory

The coordinator moves profile action values from qualification into the frozen session for the root and immediate decisions in the same card context. The node ID identifies the ordered path within the session. Each entry comes from the acting seat’s traversal with the same opponent reach and payoff basis as replay. Best-response values stay separate. Further training clears the values. Cancellation and replacement discard the worker. Entries that do not fit, deeper decisions and chance arrivals retain the original evaluator. Repeat requests also benefit from the existing bounded worker view cache.

The [layout allowance](../../postflop-core/src/river/layout.rs) covers the 512 KiB successor budget, container overlap, worker view cache and message buffers. Chance lanes do not replicate captured rows. No extra EV payload is sent at solve time. Exact serialized views are tested against capture disabled, including zero reach and parallel evaluation. Projection, peak allocator requests, WASM linear memory and sampled browser-process RSS answer different questions. RSS sums can double count shared pages and miss short peaks.

## Decision and measured scope

**Keep all three menus available as explicit study tools. Keep Custom as the default.** Raise has the strongest case for further testing, with several starting sizes and a familiar raise option. Root saves memory and can lower runtime, but its missing raises mattered in the small rainbow test. Wide is useful when the other seat's starting grid matters. None of these menus passed the deep monotone omitted-size screen. No timing fixture with an unmeasured larger response earns a strength recommendation.

### Warm assets, fresh production worker

Each cell has 30 foreground trials on the Apple M5 with 16 GiB in headless Chrome 159. Times are seconds from worker creation to qualified delivery. Each Check measurement includes full action values. Both tolerances were interleaved with the order reversed on alternating rounds. The time limit was 15 seconds. All 240 trials qualified, with 238 inside ten seconds.

| Input | Target | p50 / p90 s | ≤10 s | NashConv % pot | First Check p90 ms |
| --- | --- | ---: | ---: | ---: | ---: |
| Connected flop · raise | Quick | 4.37 / 6.33 | 30/30 | 0.600 | 0.82 |
| Connected flop · raise | Standard | 6.84 / 9.40 | 28/30 | 0.267 | 1.49 |
| Trips flop · raise | Quick | 1.99 / 2.69 | 30/30 | 1.386 | 0.52 |
| Trips flop · raise | Standard | 3.66 / 5.01 | 30/30 | 0.499 | 0.38 |
| Rainbow turn · raise | Quick | 0.91 / 1.42 | 30/30 | 1.638 | 0.86 |
| Rainbow turn · raise | Standard | 1.52 / 2.21 | 30/30 | 0.412 | 0.87 |
| Rainbow river · unchanged | Quick | 0.021 / 0.034 | 30/30 | 1.195 | 0.71 |
| Rainbow river · unchanged | Standard | 0.032 / 0.050 | 30/30 | 0.378 | 0.85 |

All eight groups met the empirical 90% worker goal. The Wilson 95% intervals for the ten-second fraction are 88.65–100% for 30/30 and 78.68–98.15% for 28/30. Host load varied. The sample cannot certify a long-run success rate of 90%. The largest first and repeat Check times were 10.38 and 5.19 ms, respectively. First visits beyond the immediate decision layer have no comparable speed guarantee.

**Misses outside this cohort** include the same connected raise flop at 11.01 seconds on Quick after clearing the isolated browser's HTTP cache. This probe includes fresh worker startup and asset fetches but cannot ensure a cold OS or compiler cache. The one-pass screen took 14.17 seconds on connected wide Quick and hit the cap on Standard. Connected Custom took 13.36 seconds on Quick and hit the cap on Standard. Connected root took 9.07 and 14.01 seconds. The two-tone turn with raise took 2.73 and 5.24 seconds, and with wide 3.26 and 6.98 seconds. The monotone turn took 7.57 and 11.89 seconds with raise versus 5.14 and 9.99 seconds with root. The rainbow flop and deep full-range turn with raise both hit the cap at each tolerance. Limits are measurement stops only. A live solve keeps running.

The **production form** measured 0.04 seconds for the default river at Quick. An initial 6bb-pot, 10bb-stack prototype with the editor's original ranges took **33.51 seconds Quick and 61.98 seconds Standard** at 48 and 96 updates. The development Quick observation was 16.29 seconds. These are different games from the repeated worker inputs. Its pot raise also collapsed to all-in, so the final teaching example uses a different explicitly labeled game. This does not improve the measured broad game. One hidden-tab warmup was excluded and retained in the raw log. No p90 is claimed for these single observations.

### Form to usable frame

After each preview settled, Chrome submitted the form via keyboard, alternating Standard and Quick. The editor measured its first usable frame to 10 ms precision. Each submission created a new worker. Browser assets could be warm. Each group reached 30/30 within ten seconds, with a Wilson 95% interval of 88.65–100%. These samples exclude preview and editing time.

| Production form | Target | p50 / p90 seconds | NashConv % pot |
| --- | --- | ---: | ---: |
| Load 13bb pot-raise example, 3 weighted combos each | Quick | 1.06 / 1.52 | 0.927 |
| Same example | Standard | 1.36 / 1.99 | 0.390 |
| Fresh editor, switch to turn and select raise | Quick | 0.48 / 0.63 | 1.358 |
| Same turn | Standard | 0.78 / 1.03 | 0.308 |

The demo uses a 1 GiB budget. The turn keeps the default 512 MiB and initial ranges. These are separate inputs from the worker benchmark and the small response audit. Their omitted-size exposure remains unverified. The demo loads only by explicit request. No user-entered range or benchmark was reduced to obtain these timings.

### Omitted bets

The independent native audit uses full-precision probabilities from the solver and a 16-update first check followed by doubling up to 512. This schedule differs from the browser. Small weighted fixtures contain three exact combinations per seat with overlapping cards. Their labels refer to board families, and their strategies cannot be attributed to the benchmark populations. The paired and deep families were held out before measurement.

| Raise menu on small turns | Standard own NC % | Common control NC % | Expanded gains OOP / IP bb | Expanded exploitability bb | Added NC % Quick / Standard |
| --- | ---: | ---: | ---: | ---: | ---: |
| Rainbow · 18bb behind | 0.077 | 0.329 | 0.00185 / 0.00125 | 0.00155 | 0.298 / 0.0007 |
| Paired · 24bb behind | 0.187 | 0.205 | 0.01647 / 0.00969 | 0.01308 | 0.217 / 0.031 |
| Monotone · 195bb behind | 0.338 | 0.414 | 0.59688 / 0.05171 | 0.32429 | 5.499 / 6.148 |

The [offline screen](../../scripts/postflop/menu-screen.mjs) applies the requested separate limits on **additional** NashConv with frozen larger-game continuations. At Quick (≤2% of pot), all three smaller menus passed on rainbow and paired and failed on deep monotone. At Standard (≤0.5%), only raise passed on rainbow, all three passed on paired and none passed on deep monotone. The unchanged river added zero. The paired and rainbow results depend on continuation behavior. With passive check/call after omitted actions, Standard raise added 25.01%, 141.07% and 76.89% on the three turns respectively. The 141% is possible because future wagers can exceed the starting pot. A passing screen under one extension does not establish robustness.

The Standard deep raise menu added 0.58261bb OOP and 0.03219bb IP. The combined larger-tree NashConv rose to 6.486% of the starting pot. The exact benchmark connected flop and both full-range stress cases exceeded the independent pairwise audit bounds even for one restored size. The audit caps are 60,000 projected public nodes, 6 million private pair-nodes and a 512 MiB solver budget. Those attacks remain **unverified**. The live app displays the selected game’s convergence only.

**Next experiment.** Test 33% river bets for both seats jointly with the starting raise choice on fresh deep turns. At 512 updates the deep root plus river-small control failed Standard. The exploratory 2,048-update follow-up qualified it, reducing common-tree NashConv by 0.29135bb at +505 ms and +334,784 allocator bytes. Restoring a pot raise alone reduced it by 0.02327bb at +73 ms and +444,186 bytes. Restoring the small IP turn bet alone reduced it by 0.00997bb at +34 ms and +154,006 bytes. Adding that same river size to **raise** instead of root worsened common-tree NashConv by 0.20455bb. These single-run native deltas are diagnostic. Cross the two choices at fixed update and timing budgets before proposing a new menu.

### Before and after navigation

Five matched Quick screen inputs reproduced the original strategy key, exact quality, game key and update count. To check the effect of changing host load, a separate four-round comparison alternated the original and final worker builds and reversed the order of the two connected menus. Each row below compares four qualified trials per build, with a 30-second limit. Median times use the middle pair for even sample counts.

| Connected flop | Worker before → after | First Check before → after | Repeat before → after |
| --- | ---: | ---: | ---: |
| Raise | 5.897 → 6.024 s | 285.11 → 0.87 ms | 0.22 → 0.31 ms |
| Wide | 8.489 → 9.080 s | 552.85 → 1.23 ms | 0.23 → 0.36 ms |

The initial solve medians increased by 2.2% and 7.0%, respectively. The sample is small, with changes even in training time outside the capture path. Treat the solve overhead as unresolved. Keep the bounded immediate cache for the navigation gain. Profile the added traversal work before extending capture deeper. Repeated reads were already fast.

### Resource gates

The selected backend at a decimal 2 GB budget fit 18/24 original games and 20/24 for each smaller menu. All 96 projections and game identities matched before and after the cache change. In particular, the deep full-range flop still required 13.752 GB for root or 24.610 GB for raise, and both were refused. There is no time budget that repairs this refusal.

| Repeated input | Layout MB | Peak allocator MB | WASM MB |
| --- | ---: | ---: | ---: |
| Connected raise | 610.5 | 469.8 | 471.3 |
| Trips raise | 164.0 | 65.5 | 67.0 |
| Rainbow turn raise | 96.7 | 16.5 | 17.8 |
| Rainbow river | 68.2 | 0.3 | 1.4 |

Separate connected-raise sampling reached **1,459,240,960 bytes** summed Chrome-process RSS over 20 one-second samples, covering both targets. This estimate includes the page and browser overhead. It cannot serve as a safe physical memory limit.

### Verification record

- Passed both WASM builds, hash verification and both native release test configurations (116 tests total). The six native audit example tests and six browser benchmark / screen tests passed separately. Regeneration left dependency notices unchanged.
- The full app run passed 650 tests with 107 opt-in skips. The original postflop parity run passed 162 with 29 opt-in benchmark skips. After adjusting the teaching example, the targeted session, solver and component suite passed 116 tests, the final parity run passed 163 with 29 skipped, and standalone type checking passed. The wider saved-library suite had already completed and was not repeated for the example-only change.
- Development QA used isolated headless Chrome with a muted temporary profile. Browser-harness and browser-use checked the menu. Desktop 1440px and mobile 375px screenshots, both themes, reduced motion, keyboard labels, chip-capped previews, memory refusal, reversal to Custom, the ten-second warning, cancellation, rapid replacement, Check, bet, raise, turn and river arrivals, board replacement, undo and reset were exercised. Practice loaded a 20bb hand and saved river, turn and flop studies loaded. No application console errors were observed in the instrumented flows.
- Build warnings included the Webpack worker / WASM thread helper chunk cycle and the existing Edge runtime deprecation. The Rust build reported the nightly atomics warning and an existing unused native item. Cross-origin isolation and both serial and threaded production workers were verified.
- Unmeasured cases include full-game exploitability, arbitrary omitted sizes, first visits to all deeper histories, a population latency guarantee and memory on other hardware. The optional legacy timing pilots, separate native Practice test suite, training and deployment were outside this implementation.

## Reproduction

The isolated checkout was `/Users/davidvayntrub/.codex/worktrees/9da3/pokersolver`. The assigned clean checkout at `4e7dfc6d1` was stale. Work started on `fast-postflop` at local `origin/main` (`20a08c6c6328bdedc15d3616614a83cfda81285e`). The receipt pins the working files and generated binaries separately. The general study runs from `components/solver/RiverWorkspace.tsx` through `lib/postflop/{client,worker}.ts` and the scalar or threaded `postflop-core` WASM package. Practice and saved-study routing are unchanged.

From the repository root, with Node 26.3.0, Rust 1.97.1, nightly-2025-11-15, and wasm-pack 0.13.1, run the expensive commands serially.

```sh
npm ci --prefer-offline --no-audit --no-fund
npm run build:postflop-core:threaded
npm run test:postflop-core
cargo test --release --locked --manifest-path postflop-core/Cargo.toml --features allocation-tracking --example betting_menu_audit
node --test scripts/postflop/browser-benchmark.test.mjs
npm run typecheck
npm test
npm run build
D=$(mktemp -d)
POSTFLOP_MENU_OUTPUT="$D" node_modules/.bin/vitest run lib/postflop/menu-audit.test.ts
for input in responses extended-0.005 extended-0.02; do
  cargo run --release --locked --manifest-path postflop-core/Cargo.toml \
    --features allocation-tracking --example betting_menu_audit \
    < "$D/$input.json" > "$D/$input-result.json"
  node scripts/postflop/menu-screen.mjs < "$D/$input-result.json" > "$D/$input-screen.json"
done
gzip -dc data/postflop/fast-menus-2026-12-13.raw.json.gz > "$D/trials.json"
```

For the cross-build comparison, the unchanged build was available in a second checkout at the same revision. Run both production servers on different loopback ports, activate one tab at a time and replay the `paired` rows serially. The worker SHA-256 stayed identical through the final example change. The initial 10bb prototype used the existing 10bb example with the pot set to 6bb and both flop opens set to 33%, 75%, 125%, with the raise menu. Its single timings remain in the raw `ui` file.

The [fixture generator](../../lib/postflop/menu-audit.test.ts) exports all 96 inputs, preflight results, the original response study and both exploratory follow-ups. Benchmarks use a decimal 2,000,000,000-byte budget. The editor's 2 GiB choice is larger. The production selector uses serial execution for small trees, otherwise four or eight lanes when available and within budget. The lane count of zero in a preflight denotes serial execution.

Start `npm run dev` for interaction checks. Stop it before benchmarking. Serve the build with `npm start -- -p 31973`. In isolated, muted, foreground headless Chrome, navigate to `/solver` and submit the river example to identify the actual production worker URL from the resource entries. Verify cross-origin isolation. Load [browser-benchmark.js](../../scripts/postflop/browser-benchmark.js) and [menu-benchmark.js](../../scripts/postflop/menu-benchmark.js) in that tab. Pass the parsed fixture array and worker URL from this build. Replay the raw batch order using the following browser call, with `batch` taken from the decompressed receipt. Poll `postflopMenuReport.results` periodically and save each new row outside the tab.

```js
await postflopMenuBenchmark({
  workerUrl, fixtures, limitMs: batch.limitMs,
  jobs: batch.results.map(({ id, round, targetPotFraction }) => ({ id, round, targetPotFraction })),
});
```

Use a separate cache-clear probe before warm repetitions. Sample the isolated browser separately with `node scripts/postflop/browser-memory.mjs "$chrome_pid" "$D/rss.json" 20`. Compare on the same hardware and run no other tests, builds or timings during a batch. The timings include ordinary host background load. Worker delivery excludes form work, preview debounce, and React. The form timer starts on submission and ends on the first usable animation frame. Do not combine the two clocks.

## Subsequent work

1. [Step 7 · native recovery and memory](fast-postflop-recovery-handoff.md) freezes the 512-update high-card failure and sets separate recovery and whole-game gates.
2. [Step 8 · lightweight full-hand Practice](fast-postflop-practice-handoff.md) compares the exact routed 20bb policy with fixed-budget alternatives. Full-hand exploitability remains deferred. No model training, promotion or deployment was performed.
