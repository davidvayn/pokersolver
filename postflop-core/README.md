# Portable postflop foundation

M1 provides a validated exact-card game, configurable legal-action generation,
integer-chip transitions, root-incremental payoff settlement and bounded memory
preflight. **It does not compute a policy yet**; replies explicitly contain
`policyAvailable: false`. M2 will add river solving and worker sessions.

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

The memory layout is a projection for future flat tables, not allocated CFR
arrays or an RSS guarantee. Optional `allocation-tracking` measures live/peak
allocator requests; WASM linear memory and whole-browser/JS memory are distinct.
Only the standalone adapters enable it; legacy Practice does not. Native adapter
`--allocation-stats` writes those diagnostics to stderr without changing JSON.

Fixtures include constant-sum study payoffs, effective caps/returned wagers,
ordered public arrivals, ties/odd chips, all-ins, malformed inputs and full
ranges. The actual native/WASM parity suite covers the frozen 24-case workload
without solving it. Its short runtime is not a ten-second strategy-solve result.
