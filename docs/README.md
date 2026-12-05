# Documentation map

## Current work

- **Next solver:** [general postflop implementation plan](solver/general-postflop-implementation-plan.md).
  This is the single forward roadmap. M0–M5 provide portable rules, complete
  browser-local postflop solving and the general study workflow. M6's measured
  optimizations and [performance assessment](../data/postflop/performance-m6-validation.json)
  are complete; the full timing/memory workload still has explicit misses.
- **Portable core:** [contract](solver/postflop-core-contract.md) and
  [build/parity checks](../postflop-core/README.md). Views from all three streets
  are served only after requested NashConv qualification; no old model is substituted.
- **What runs today:** [architecture and runtime](solver/architecture.md).
- **Domain vocabulary:** [CONTEXT.md](../CONTEXT.md).
- **Working conventions and verification:** [AGENTS.md](../AGENTS.md).

## Evidence and formats

- [Accepted saved studies](solver/accepted-solutions.md): all 37 identities,
  original quality gates and recorded measurements.
- [Saved-study contract](solver/solved-spot-library.md): solve, verify and playback.
- [Flop binary format](solver/flop-shards.md): immutable manifest/shard decoding.
- [Live-policy NashConv measurement](solver/live-solver-nash-2026-11-17.md) and
  [matched turn comparison](solver/matched-turn-2026-11-17.md): conditional results,
  not a full-game certificate or a newly deployed policy.
- [Retained research findings](solver/research-findings.md): reusable lessons,
  rejected approaches and links to machine-readable audit records.
- [Neural decision rationale](adr/001-neural-opponent-policy.md): historical choice,
  not the specification of the new solver.

## Operational references

- [Native crate](../preflop-solver/README.md) and
  [push/fold artifacts](../preflop-solver/artifacts/README.md).
- [Local research safeguards](solver/local-blueprint-runbook.md) and
  [optional paid-compute safeguards](solver/cloud-blueprint-runbook.md).
- [Optional DynamoDB hosting](../infra/README.md). Neither current embedded
  Practice nor static saved studies require it.
- [Neural software provenance](../preflop-solver/neural/OPEN_SOURCE_SOFTWARE.md)
  and [test fixture provenance](../preflop-solver/tests/fixtures/README.md).

## Historical documents

Superseded root/rake/neural plans and dated experiment diaries were consolidated
on 2026-11-29. Their complete text is recoverable from the last pre-cleanup commit,
`10cf425d97a0e940a1b50c8239b4a1dd13b43cba`, without a second archive directory:

```bash
git show 10cf425d9:plan.md
git show 10cf425d9:docs/solver/rake-implementation-plan.md
git ls-tree -r --name-only 10cf425d9 docs
```

Machine-readable protocols, audit JSON, accepted catalogs/manifests, model files,
source, tests and immutable serving bytes were preserved. A historical report's
test results are not evidence that those checks ran during this cleanup.
