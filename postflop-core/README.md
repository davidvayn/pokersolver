# Portable postflop core

M1 provides a validated exact-card game, configurable legal-action generation,
integer-chip transitions, root-incremental payoff settlement and bounded memory
preflight. Its `inspect`/`replay` replies still contain `policyAvailable: false`.
M2/M3 add complete river-only or joint turn/river solving through
`river::RiverSolve` and the compatible `RiverSession` web-WASM adapter. Flop
requests fail explicitly rather than using leaves.

The crate has no model, filesystem, network, Node or browser dependency in its
mathematics. `cards` and `evaluator` are the existing native implementations;
`preflop-solver` preserves its public module paths through re-exports. Native
and WebAssembly adapters execute the same validation/replay code.

See [the frozen contract](../docs/solver/postflop-core-contract.md) and
[implementation plan](../docs/solver/general-postflop-implementation-plan.md).
`lib/postflop/types.ts` is the transport shape; the Rust parser validates inputs.

## Build and verify (from repository root)

```bash
npm run build:postflop-core
npm run test:postflop-core
```

The build produces a native stdin-JSON adapter and regenerates the committed
web binding/WASM in `lib/postflop/pkg/`, with source/output SHA-256 provenance.
Generated files are edited only by this build. The existing one-street WASM and
its public runtime copy are separate and unchanged.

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
RSS guarantee. River solving enforces its additional working-layout projection.
Optional `allocation-tracking` measures live/peak
allocator requests; WASM linear memory and whole-browser/JS memory are distinct.
Only the standalone adapters enable it; legacy Practice does not. Native adapter
`--allocation-stats` writes those diagnostics to stderr without changing JSON.

Fixtures include constant-sum study payoffs, effective caps/returned wagers,
ordered public arrivals, ties/odd chips, all-ins, malformed inputs and full
ranges. The actual native/WASM parity suite covers the frozen 24-case workload
without solving its flop cases. Turn/river solving has separate exact audits and
prespecified pilots; neither a preflight nor a single pilot is a p90 claim.

## Turn/river sessions

`RiverSession(JSON.stringify({game, options}))` accepts the same `GameSpec` with
four or five public cards, `targetPotFraction` (default 0.005; stricter targets supported)
and `memoryBudgetBytes` (default 512MiB). Options may be omitted as a whole.
`step(1..64)` advances alternating full-tree DCFR; `check()` freezes/qualifies
its reach-weighted average, returning both profile/response values and NashConv.
`view(strategyKey, JSON.stringify(path))` serves only a qualified frozen
policy. A subsequent training step invalidates that snapshot. Views contain
exact per-combo frequencies, posterior weights, conditional action EVs and
terminal range values; zero-reach lines are marked and missing EVs stay null.
Free the session explicitly after use. Regrets are never exported.

Turn sessions train one policy across every legal river and future betting
history. At chance nodes, select a `chanceCards` entry using the reserved path
event `card:<integer>`, e.g. `["check","check","card:4"]`. Card probabilities
condition on both ranges and the selected actions; they are not generally 1/48.
Exact chance integration uses 1/44 per compatible private deal, masking both
holdings once. River views use the same frozen key without training again.
Private rows blocked by the new card are absent; zero-reach EVs remain null.
Exact board kernels are shared across histories, but policy rows are not.

`lib/postflop/client.ts` owns the browser-worker lifecycle. Cancel, replace and
dispose terminate the worker, including during synchronous WASM work. Ten-second
warnings do not cancel or relax quality. Worker batches yield through a
MessageChannel without a nested-timer clamp. Navigation uses the same pinned
policy, not another solve. The UI exposes this under `/solver` alongside the
preserved existing full-hand study.

The native `river` binary reads `{game, options?, iterations?, dump?, path?}` on
stdin for deterministic audits. `dump` exports only the frozen policy, never
regrets; it is an audit helper, not the browser serving format. Its JSON export
overhead is separate from the bounded browser-view budget.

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
