# Portable postflop core

M1 provides a validated exact-card game, configurable legal-action generation,
integer-chip transitions, root-incremental payoff settlement and bounded memory
preflight. Its `inspect`/`replay` replies still contain `policyAvailable: false`.
M2–M4 add complete river-only, joint turn/river or joint flop/turn/river solving
through `river::RiverSolve` and the compatible `RiverSession` web-WASM adapter.
Every configured future decision belongs to the same game, without neural leaves.

Rules, payoffs and exact best responses have no model, filesystem, network,
Node or browser dependency. Two optional DCFR initializers embed fitted
action tables. The [original model](../docs/solver/learned-policy.md) and
[history and range model](../docs/solver/conditioned-policy.md) each have a
versioned fitting recipe. `cards` and `evaluator` are the existing native implementations;
`preflop-solver` preserves its public module paths through re-exports. Native
and WebAssembly adapters execute the same validation/replay code.

See [the frozen contract](../docs/solver/postflop-core-contract.md) and
[implementation plan](../docs/solver/general-postflop-implementation-plan.md).
`lib/postflop/types.ts` is the transport shape; the Rust parser validates inputs.

The native-only [continuation comparison](../data/postflop/continuation-comparison-2026-12-08.json)
is an experimental reconstruction benchmark, not an additional public solver.
It does not change the WASM session, Practice or accepted studies.

## Build and verify (from repository root)

```bash
npm run build:postflop-core:threaded
npm run test:postflop-core
```

The build produces a native stdin-JSON adapter and regenerates the committed
web binding/WASM in `lib/postflop/pkg/` and `pkg-threaded/`, with source/output SHA-256 provenance.
Generated files are edited only by this build. M7 retired the uncalled old
one-street crate and its separate runtime copy; this crate and its artifact
identities were not changed by that cleanup (see the architecture reference).

Requests have `schemaVersion: 1`, `op: "inspect" | "replay"`, `game`, optional
`events`, and optional terminal `showdown` cards. Inspection does not access a
private deal. Invalid input returns a typed error, not guessed strategy/values.
`canonicalGameJson` supplies the exact UTF-8 bytes behind `gameKey`; consumers
must not re-stringify an object with different field/float formatting to hash it.

Current input-safety bounds are 1MiB JSON, 1,326 entries per seat, 16 configured
sizes per grid and 256 replay events. A bounded structural census visits at
most 100,000 histories/depth 128. If incomplete, its total estimate/fit flag are
null; it never claims an oversized game fits. These are explicit preflight/
transport limits, not implicit strategic pruning or the UI's three-size default.

M1 inspection's memory layout is a projection, not allocated CFR arrays or an
RSS guarantee. Solving enforces its additional working-layout projection.
Optional `allocation-tracking` measures live/peak
allocator requests; WASM linear memory and whole-browser/JS memory are distinct.
Only the standalone adapters enable it; legacy Practice does not. The M1 native adapter
`--allocation-stats` writes those diagnostics to stderr without changing JSON.

Fixtures include constant-sum study payoffs, effective caps/returned wagers,
ordered public arrivals, ties/odd chips, all-ins, malformed inputs and full
ranges. The actual native/WASM parity suite covers the frozen 24-case workload
before strategy allocation. Complete solving has separate exact audits and
qualification pilots; neither a preflight nor a single pilot is a p90 claim.

## Complete postflop sessions

`RiverSession(JSON.stringify({game, options}))` accepts the same `GameSpec` with
three, four or five public cards, `targetPotFraction` (default 0.005; stricter targets supported)
and `memoryBudgetBytes` (default 512MiB). Options may be omitted as a whole.
`step(1..64)` advances alternating full-tree DCFR; `check()` freezes/qualifies
its reach-weighted average, returning both profile/response values and NashConv.
`view(strategyKey, JSON.stringify(path))` serves only a qualified frozen
policy. A subsequent training step invalidates that snapshot. Views contain
exact per-combo frequencies, posterior weights, conditional action EVs and
terminal range values; zero-reach lines are marked and missing EVs stay null.
Free the session explicitly after use. Regrets are never exported.

The worker uses `checkpoint()` on the existing update schedule. A failed
target check returns only `gameKey`, `iterations` and `quality` after the same
full response and numerical checks. Once qualified, the result is the same
full snapshot as `check()`, including the canonical strategy hash. Calling
`check()` directly still hashes an unqualified policy for offline audits.

Sessions train one policy across every supported future card and betting
history. At chance nodes, select a `chanceCards` entry using the reserved path
event `card:<integer>`, e.g. `["check","check","card:4"]`. Card probabilities
condition on both ranges and the selected actions; they are not generally 1/48.
Exact chance integration uses 1/45 on the flop then 1/44 on the turn per
compatible private deal, masking both holdings once per arrival. Views use
the same frozen key without training again.
Private rows blocked by the new card are absent; zero-reach EVs remain null.
Card-independent betting geometry is shared across arrivals; exact strength/
blocker kernels are cached by board card set. Ordered turn/river histories and
policy rows remain separate even when the terminal board set matches. No suit
symmetry, strategic bucketing or precision reduction is used.

`lib/postflop/client.ts` owns the browser-worker lifecycle. Cancel, replace and
dispose terminate the worker, including during synchronous WASM work. Ten-second
warnings do not cancel or relax quality. Worker batches yield through a
MessageChannel without a nested-timer clamp. Navigation uses the same pinned
policy, not another solve. The UI exposes this under `/solver` alongside the
preserved existing full-hand study.

`lib/postflop/session.ts` adds the M5 study controller above that transport.
Edits invalidate the strategy but retain its line; restoration serves only a
verified prefix and marks unapplied events. Future-card replacements reuse the
frozen policy. Terminal/chance replies include the actual preceding decision
for board-correct review. `protocol.ts` rejects malformed or mismatched values
before rendering. These workflow additions change neither this crate nor its
generated WASM. The contract's M5 section defines the recovery semantics.

The native `river` binary reads `{game, options?, iterations?, checkpoints?, dump?, path?}` on
stdin for deterministic audits. `dump` exports only the frozen policy, never
regrets; it is an audit helper, not the browser serving format. Its JSON export
overhead is separate from the bounded browser-view budget.
Its `phases` report preparation, training, freeze/profile/response qualification
and first-view times separately from the deterministic snapshot.
Optional strictly increasing checkpoints must end at `iterations`; they inspect
one uninterrupted training trajectory rather than restarting each solve.

## Exact bounded execution backends

Dense layouts retain two f64 tables for regrets and averages. The versioned
[`wide-flop-compact` schedule](../docs/solver/dcfr-compact-2026-12-27.md)
stores those tables as i16 and u16 with separate f64 scales. The
[`wide-flop-accelerated` schedule](../docs/solver/dcfr-accelerated-2026-12-27.md)
uses the same layout and reads the codes directly on eligible river decisions.
[`wide-flop-priority`](../docs/solver/dcfr-priority-2026-12-28.md) also adjusts
large river wager regret weights and ranks independent turn jobs by estimated
river deviation gains. [`wide-flop-adaptive`](../docs/solver/dcfr-adaptive-2026-12-28.md)
retains this queue and refreshes opening values within each eligible
river walk. It doubles opening seed scales and uses cubic averaging.
[`wide-flop-selective`](../docs/solver/dcfr-selective-2026-12-29.md)
rotates early river average updates, while all regret and payoff calculations
still run on every walk. Eligible all-in rows share the turn job queue.
Each visited
node is normalized into bounded scratch. Frozen views, both best responses
and hashes normalize the same average rows on demand in f64. Earlier
algorithms preserve their original arithmetic and replay identities.
The implementation-specific `postflop_solver_plan(json, 0|4|8|10)` export reports
the complete retained-row/node/scratch bound and fit before table allocation.
It is separate from M1 inspection's historical proposed-layout census. Native
`river --solve-plan 0|4|8|10` exposes the same allocation-free preflight.

Eligible larger browser games share one tree and two tables across bounded
chance-branch lanes. Rust splits disjoint contiguous subtree slices; the parent
reduces child values in original public-card order. No nested parallelism,
private-hand abstraction or copied per-worker tables are
used. Four, eight and ten lanes use three, seven and nine helper workers
respectively, plus the coordinator. The threaded module requires shared
memory and SIMD128. The worker checks both features before selecting a pool.
A flop with at least four million projected action cells can use ten lanes
on a device reporting at least ten hardware threads, subject to preflight.
Whole turn branches are assigned on demand so faster cores can do more work.
Small games, rivers, unsupported environments and jobs whose extra scratch
cannot fit keep the exact serial path. The selected lane count is diagnostic,
not a strategy quality claim. Cancel/replacement disposes the entire task-owned
worker tree and its shared memory. Pool initialization failure is an error, not
permission to substitute another game or serve an unchecked policy.

Regeneration requires stable Rust/wasm-pack plus upstream's tested
`nightly-2025-11-15`, `rust-src` and its `wasm32-unknown-unknown` target:

```bash
rustup toolchain install nightly-2025-11-15 --profile minimal --component rust-src --target wasm32-unknown-unknown
npm run build:postflop-core:threaded
```

The script pins build flags/toolchain in its manifest; deployment builds consume
committed assets and need no nightly compiler. The shared module's 4GiB virtual
maximum is not a reservation or increased solve budget. Runtime counters and
whole-browser RSS still measure different things. Cross-origin isolation headers
remain mandatory for shared memory. Rayon is MIT/Apache-2.0; the generated
wasm-bindgen-rayon helper is Apache-2.0. Full third-party notices are regenerated
at [`public/licenses/postflop-core.txt`](../public/licenses/postflop-core.txt).
Native feature `parallel` enables the same disjoint-subtree execution; use
`RAYON_NUM_THREADS=1`, `3`, `7` or `9` to select serial, four, eight or ten lanes
when running the standalone binary outside a pool.

```bash
POSTFLOP_RIVER_BENCHMARK=1 npx vitest run lib/postflop/river.benchmark.test.ts --disableConsoleIntercept --reporter=verbose
```

This checks all eight frozen river cases through native and WASM, including
full support and multiple raises. [M2 evidence](../data/postflop/river-m2-validation.json)
records one fresh-policy pilot per case; it excludes browser delivery and is
not final latency qualification. Independent pairwise TS checks verify every
action EV/history on a bounded weighted fixture; a full-range Rust pairwise
oracle checks the compact terminal kernel. No foreign solver code was imported.

```bash
POSTFLOP_TURN_BENCHMARK=1 npx vitest run lib/postflop/turn.benchmark.test.ts --disableConsoleIntercept --reporter=verbose
# Add POSTFLOP_TURN_WIDE=1 for the five wider, unchanged prespecified turn pilots.
```

The bounded pilots explicitly declare their smaller betting grids; they are not
the full latency matrix. The deep/full stress tree fails preflight, with no
silent range/action reductions. See the forward plan for current qualification
and remaining performance limits.

```bash
POSTFLOP_FLOP_BENCHMARK=1 npx vitest run lib/postflop/flop.benchmark.test.ts --disableConsoleIntercept --reporter=verbose
# Add POSTFLOP_FLOP_RSS=1 on macOS for a separate native maximum-RSS measurement.
```

[M4 evidence](../data/postflop/flop-m4-validation.json) records explicit narrow/
broad open-tree pilots and the unchanged full-support short-facing M0 case.
All eight original flop cases remain visible, including memory refusals and an
unmeasured fitting case. The accepted broad pilot exceeds ten seconds; these
results do not establish M6's whole-browser memory or repeated latency target.

## M6 performance evidence

Traversal scratch is reused by depth, including mandatory frozen-policy profile/
best-response checks. Both checks share identical opponent reach and terminal
kernels, retaining separate policy-expectation and best-response recurrences.
Terminal kernels reuse tied-rank card marginals. The follow-up layout normalizes
each visited node into scratch instead of maintaining a full policy copy between
alternating traversals. Exact-zero training
subtrees are skipped only when **both** own averaging reach and opponent
counterfactual reach vanish; a zero in either one alone is insufficient. These
changes retain the f64 algorithm, arithmetic order, action tree and reference
policy fingerprints. Numerical tests include sparse/tied/blocked ranges and
zero-reach cases.

The worker reuses identical frozen continuation JSON through a bounded LRU;
identity, invalidation and quota semantics are specified in the
[core contract](../docs/solver/postflop-core-contract.md#m2-river-policy-and-browser-session).

Opt-in probes (outside normal CI):

```bash
# Save the old release binary before rebuilding a candidate; use the same host.
POSTFLOP_PERFORMANCE=1 POSTFLOP_BASELINE_NATIVE=/absolute/path/to/old/river POSTFLOP_PERFORMANCE_REPORT=/tmp/poker-m6-native-final.json npx vitest run lib/postflop/performance.benchmark.test.ts --maxWorkers=1
# Measure one scalar/SIMD artifact per separate process. No concurrent compiles.
POSTFLOP_PERFORMANCE=1 POSTFLOP_WASM_PILOT_REPORT=/tmp/poker-m6-wasm-candidate-final.json npx vitest run lib/postflop/performance.benchmark.test.ts --maxWorkers=1
# Export all 24 original cases plus explicitly named smaller flop pilots.
POSTFLOP_PERFORMANCE=1 POSTFLOP_FIXTURES_PATH=/tmp/poker-m6-fixtures.json npx vitest run lib/postflop/performance.benchmark.test.ts --maxWorkers=1
```

`POSTFLOP_WASM_PATH` selects a separately built probe artifact. The native pair
probe alternates AB/BA order and requires identical frozen policy/quality for
identical updates. Short probes deliberately may not qualify NashConv. The
optional `POSTFLOP_THROUGHPUT_REPORT` measures independent two-process work; it
does not claim a faster single solve or introduce browser threads.
`POSTFLOP_VIEW_CACHE_REPORT` compares repeated exact view reads with and without
the primed cache, independently of fresh solving and UI delivery.

For browser measurements, use the repository's isolated headless Chrome rules.
Load `scripts/postflop/browser-benchmark.js` through browser-harness CDP in the
Solver tab, and call `postflopBrowserBenchmark` with the exported fixtures,
options and the actual worker URL observed after a normal UI solve. Transfer
large JSON in <=12KB chunks to respect the harness IPC line limit. The function
runs fresh workers serially; inspect `postflopBrowserSummary()` for progress and
`postflopBenchmarkReport` for results. It measures worker construction through
result delivery, **not** form parsing or React's first usable frame. Measure the
UI's own form-to-frame timer separately. A measurement cap terminates that
benchmark worker and records an unqualified limit, not a solver quality pass.

Use >=30 repeats before claiming even an empirical per-case latency result;
report uncertainty and keep refusals/slow cases visible. The low-frequency
`scripts/postflop/browser-memory.mjs ROOT_PID OUTPUT_JSON [SAMPLES]` samples only
the task-owned Chrome process tree. RSS sums count shared pages repeatedly and
can miss between-sample peaks; they are distinct from allocator/WASM diagnostics.
All timing runs are serial with no competing compiles/tests. No foreign engine,
license change, precision reduction or silent grid/range reduction is involved.

## Native continuation comparison

```bash
cargo build --release --manifest-path postflop-core/Cargo.toml --example continuation_compare --features allocation-tracking
node scripts/postflop/compare-continuations.mjs --repeats 10
node scripts/postflop/compare-continuations.mjs --fixtures fresh-8-dry,fresh-8-monotone,fresh-16-connected,fresh-16-paired,turn-8-stream,turn-32-stream --repeats 10
node scripts/postflop/compare-continuations.mjs --fixtures turn-8-stream,turn-32-stream --compact --repeats 10
cargo test --release --manifest-path postflop-core/Cargo.toml --test continuation_compare --features allocation-tracking
```

The script emits JSON to stdout and short progress to stderr. It uses macOS
`/usr/bin/time -l` for whole-native-process peak RSS and controlled allocation
counters for the solve phase. Source preparation, fresh-process wall time and
optimizer time are separate; regeneration from a prepared source is **not** a
from-scratch solve. Tests/builds must not compete with latency measurements.

Both adapters use the same exact all-in river game, safety summaries, DCFR
parameters and whole-game response evaluator. The multi-valued adapter's menu
is complete for this deliberately small game; this does not measure an
approximate four-policy flop leaf model. Its protected player's contingent plans
are Take, Follow/Fold and Follow/Call. A different action tree is rejected, not
silently reduced to these choices.

The turn pilots force check/check before the public river, then allow every
declared river action. All 48 arrivals, exact card removal and blocked zero-mass
private rows remain represented. This isolates public-chance reconstruction;
it does **not** establish safety for a strategic turn trunk or general flop game.
Compact recipes pin source/game/summary identities, discard the replaced IP bet
policy and all per-river pair tables, and regenerate only one child's exact
payoff kernel at a time. Untouched policy rows stay explicit. Recursively
training the trunk without a full source solution is investigated separately below.

## Native source-free CFR-D pilot

```bash
cargo build --release --manifest-path postflop-core/Cargo.toml --example cfrd_trunk --features allocation-tracking
node scripts/postflop/cfrd-pilot.mjs --spots turn-dry,turn-paired,turn-flush --updates 512 --repeats 2
node scripts/postflop/cfrd-pilot.mjs --spots turn-dry,turn-paired,turn-flush --updates 1024 --repeats 1
node scripts/postflop/cfrd-pilot.mjs --spots flop-dry --updates 32,128 --repeats 1
node scripts/postflop/cfrd-pilot.mjs --spots flop-dry,flop-paired --updates 256 --repeats 1
cargo test --release --manifest-path postflop-core/Cargo.toml --test cfrd_trunk --features allocation-tracking
```

This is a **native research adapter**, not the browser backend. The decomposed
process starts from rules/payoffs and empty trunk regrets, never a full source
policy. It retains flop/turn regrets and realization averages, streams one
disposable river child at a time, and averages both seats' counterfactual safety
values. Terminal rank/runout caching is exact and bounded to 64 board entries.
All private rows, including zero-own-reach and future-card-blocked rows, remain
represented. Child games keep the original root payoff basis and private prior;
they are not separately validated posterior `GameSpec`s.

The default cut is **before** public river chance. This removes a factor of 48
in boundary-summary count, not any river or betting action. Recovery's Take/
Follow decision is also before that card, so it cannot see a future arrival.
Two separate safety gadgets reconstruct the two players; the complete configured
game's independent pairwise evaluator measures their combined strategy. A
SHA-pinned recipe contains the original input, trunk policy, CFV envelopes and
recovery settings, but no regrets or child policies. JSON round-trip, missing
records, settings changes and deterministic recovery are checked.

Approximate child-profile CFVs can be infeasible safety constraints. The default
stores conservative **counterfactual best-response envelopes**, while keeping
profile CFVs for trunk regret training. The discounted-trunk pilot discounts
realization averages and safety summaries identically. Ordinary uniform CFR-D
remains a control (`--uniform-trunk`); `--profile-summaries` and `--after-river`
isolate the old summary/cut choices. Pass those flags to the script or append
them after numeric arguments to the native example. This is a measured algorithm
variant, not a new general convergence/safety proof. The original-game frozen
NashConv gate is unchanged at 0.5% of starting pot; unfinished local solves and
safety residuals are reported separately, never silently counted as passing.

Eight explicit strategic fixtures use **two exact weighted holdings per seat,
2bb pot/2bb stacks, a 1bb opening size plus all-in and no raises**, with every
future public card and betting continuation. They are not replacements for the
24 production workloads or unrestricted Hold'em. Native support is explicitly
capped at eight holdings/seat and 250,000 public nodes; exceeding a cap refuses
rather than pruning. General recursive cuts, a complete production memory
ledger, scalable serving/cancellation and browser qualification remain required.

The script checks source/binary freshness, matched game keys/targets and repeated
recipe identities. Its `qualityPass` also includes every reported child,
reconstruction and conservation gate, not only whole-game NashConv. It records
construction/training/JSON round-trip/recovery/
whole-game evaluation, separate fresh-process wall time, controlled peak
allocation and macOS native RSS. No result implies a ten-second browser solve.
Use serial measurements without competing compiles/tests.
The [recorded receipt](../data/postflop/source-free-cfrd-2026-12-08.json) includes
failed flop gates and the much faster dense baseline. The flop commands take
several minutes; they are not recommended interactive settings.

### Cheaper training children (native only)

```bash
cargo build --release --manifest-path postflop-core/Cargo.toml --example cfrd_trunk --features allocation-tracking
node scripts/postflop/cfrd-pilot.mjs --spots turn-dry,turn-paired,turn-flush --updates 512 --child-solvers dcfr,sequence-form --repeats 2
node scripts/postflop/cfrd-pilot.mjs --spots turn-dry,turn-paired,turn-flush --updates 1024 --child-solvers dcfr,sequence-form --repeats 1
node scripts/postflop/cfrd-pilot.mjs --spots flop-dry,flop-paired --updates 128 --child-solvers dcfr,sequence-form --repeats 1
cargo test --release --manifest-path postflop-core/Cargo.toml --test child_solve --features allocation-tracking
```

`--child-solver sequence-form` on the native example selects the new training
adapter. The script takes plural `--child-solvers` and reverses job order on
alternate repeats. Default DCFR behavior and its serialized recipe identities
remain unchanged. The new adapter gets a distinct algorithm/recipe identity;
it is **opt-in research**, not a public browser solver or an activation decision.

Small river games use a hand-written, bounded two-phase LP simplex and the
[sequence-form formulation](https://tomaskroupa.github.io/quarto-game-theory-course/lectures/08-solving-extensive-form-games.html#linear-programming-formulation).
One primal/dual solve returns both realization plans. Flow and original LP
inequalities, duality gap, probability rows and the existing private-hand
counterfactual response gate check the actual returned policy. Per the
[CFR-D requirement](https://arxiv.org/html/1303.4441v3#S5.SS1), a post-processing
pass repairs play at **zero own realization reach**; zero joint reach alone
never authorizes omitting a hand or its counterfactual value. Positive reaches
are not epsilon-pruned. No foreign solver/crate or license change is involved.

The LP refuses more than 128 public child nodes or 128 sequences per seat; its
tableau also bounds constraints/variables. Budget, numerical, or actual response
check failures clear all candidate rows and use the original complete DCFR child
at the same limits/target. No action/card/range pruning or uniform lookup fallback
is substituted. Final reconstruction and original-game evaluation remain the
same DCFR safety gadgets, with the same gates and 2,048-update recovery cap.

The [matched receipt](../data/postflop/cheaper-children-2026-12-10.json) records
NashConv, native fresh-process/phase times, controlled allocation and process RSS,
including failed short-budget quality/safety checks. LP children are much cheaper
but can need more trunk updates than average-policy children: faster child solves
are not automatically stronger whole-game play at equal update counts. These
remain the same two-holding, 2bb-pot fixtures, not broad-range qualification.

### Equal wall-clock allowances (native only)

```bash
cargo build --release --manifest-path postflop-core/Cargo.toml --example cfrd_trunk --features allocation-tracking
node scripts/postflop/equal-wall-pilot.mjs --budgets-ms 30000 --reserve-ms 8000 --repeats 1
node scripts/postflop/equal-wall-pilot.mjs --budgets-ms 90000 --reserve-ms 8000 --repeats 1
node scripts/postflop/equal-wall-pilot.mjs --spots flop-paired --budgets-ms 90000 --reserve-ms 12000 --repeats 1
cargo test --release --manifest-path postflop-core/Cargo.toml --test wall_budget --features allocation-tracking
```

The new native `wall SPOT total-ms reserve-ms --child-solver METHOD` mode spends
the same total **allowance**, not the same update count, on each adapter. A
total timer includes input, construction, freeze, JSON round-trip, reconstruction
and whole-game qualification. A common eight-second reserve is held for the
post-training work, based on earlier 4–5.2s flop recovery observations. In the
90-second paired-flop LP run validation instead took 8.43s, exceeding that
reserve and putting the full process 0.27s over budget. That miss is retained;
both methods are repeated on that spot with a common twelve-second reserve.
After construction it admits whole training updates using the longest observed
update plus 10% headroom; the first update is a measured-cost probe. No partial
street/card sweeps, intermediate whole-game quality checks, best-checkpoint selection or
idle padding are used. The reserve is not training time: unused headroom and
actual native/fresh-process wall times are reported separately.

Unexpectedly long updates or validation can overrun: neither is preempted. An
overrun is retained and cannot count as within-budget success. An allowance
exhausted before any update returns no strategy/score, not a uniform answer.
Quality thresholds and child/recovery caps remain unchanged. Timing controls
are outside policy identity; slicing training into single updates is tested
to preserve both adapters' fixed-update recipe hashes. Wall-run identities can
differ across repeats because actual update counts depend on machine load.

This is a benchmark-only controller. It does not replace the browser's
solve-to-quality behavior or its warning-and-continue policy after ten seconds.
The [equal-allowance receipt](../data/postflop/equal-wall-2026-12-11.json) records
both small flop fixtures, failed gates, actual utilization and memory. These
are serial pilot pairs, not a p90 timing or broad-range/browser qualification.
Controlled allocation tracking resets after fixed fixture decoding; whole-process
RSS includes that preparation too. Neither metric is whole-browser memory.

At 90s the dry flop passes every gate with sequence-form children (375 updates,
0.009255bb NashConv, 86.57s full process), versus DCFR's 99 updates, 0.037780bb
and 84.22s. The paired repeat fits the allowance but still fails the unchanged
0.010bb target: LP 352 updates/0.011367bb/84.16s versus DCFR
69 updates/0.098277bb/80.21s. Prefer LP for further native research, not public
activation; the memory/latency and generalization requirements remain open.

### Fixed-budget fresh flop validation

```bash
node scripts/postflop/cfrd-pilot.mjs --spots flop-paired --updates 512 --child-solvers sequence-form --repeats 1
node scripts/postflop/cfrd-pilot.mjs --spots flop-paired,flop-fresh-high,flop-fresh-connected,flop-fresh-monotone --updates 512 --child-solvers sequence-form --repeats 1
```

The [2026-12-12 receipt](../data/postflop/sequence-flop-validation-2026-12-12.json)
records two independent from-scratch paired-flop runs with identical frozen
recipe/NashConv: 0.007414bb at 512 trunk updates, with all quality/safety gates
passing. Full-process times are 96.72/100.09s, **not** passes of the earlier 90s
allowance or the ten-second browser goal. Only the trunk update count increased;
child error 0.002bb, recovery error 0.0002bb and both 2,048-update caps stayed fixed.

Before measurements three fresh boards were selected: Ac Jd 7h, 6c 7d 8h,
2h 6h Th. They change only board cards, not support, pot, stacks or actions.
The fixed 512-update configuration passes NashConv on all three (0.008667,
0.000458, 0.008194bb). Connected and monotone also pass every safety gate.
The high-card board **fails reconstruction**: four gadget cap hits, worst error
0.000322bb, 58 CFV-excess hits and worst excess 0.000234bb. Its training children
pass with worst error 2.7e-15bb and no LP fallback. A NashConv-only pass must not
hide this safety failure; `qualityPass` in the runner now checks all reported
child/recovery/conservation conditions.

The fresh native solves take 81.03–108.86s with about 2.15MB controlled peak and
5.4–6.0MB RSS. The tiny dense controls are much faster (0.09–0.75s across the
validation batch), but use about 17.38MB controlled peak/20.2–20.4MB RSS; this
is a decomposition/memory experiment, not a speed win over a fitting dense game.
Tests pin board-only changes and cross-check complete-game pairwise response
values against the existing core on each fresh board. This is limited conditional
native evidence, not broad-range or full-hand GTO, recursive memory certification,
browser serving qualification or permission to activate a new public backend.

### Checked pre-river recovery

The native `cfrd_recovery` example compares two separately versioned recovery
methods against one frozen trunk. The [December 14 study](../docs/solver/cfrd-recovery-2026-12-14.md)
includes a compressed high-card recipe and commands for a short audit replay
or a full matched run. The replacement removes all four gadget misses and 58
per-hand misses on that fixture. The original `cfrd_trunk` example retains its
DCFR recovery default. Both examples stay outside the portable solver.
