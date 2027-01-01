# Documentation map

## Current work

- **Next solver:** [general postflop implementation plan](solver/general-postflop-implementation-plan.md).
  This is the single forward roadmap. M0–M5 provide portable rules, complete
  browser-local postflop solving and the general study workflow. M6's measured
  optimizations and [performance assessment](../data/postflop/performance-m6-validation.json)
  are complete; the full timing/memory workload still has explicit misses.
  M7 retires the unused one-street implementation without changing either live
  solver or accepted artifacts; recovery/caller details are in architecture.
- **Portable core:** [contract](solver/postflop-core-contract.md) and
  [build/parity checks](../postflop-core/README.md). Views from all three streets
  are served only after requested NashConv qualification; no old model is substituted.
- **What runs today:** [architecture and runtime](solver/architecture.md).
- [Weighted heads-up ranges, opponent reads and decision checks](solver/deep-heads-up.md)
- [Live solver practice, automatic ranges and EV feedback](solver/live-play.md)
- **Domain vocabulary:** [CONTEXT.md](../CONTEXT.md).
- **Working conventions and verification:** [AGENTS.md](../AGENTS.md).

## Evidence and formats

- [Selective turn updates and full-range browser results](solver/dcfr-active-2026-12-31.md)
- [Full-range DCFR on expanded trees and a controlled 25 BB comparison](solver/dcfr-expanded-2026-12-31.md)
- [Learned action prior, DCFR refinement and expanded chart measurements](solver/learned-policy.md)
- [Betting history, weighted range conditioning and browser measurements](solver/conditioned-policy.md)
- [Parallel payoff evaluation and selective river averaging](solver/dcfr-selective-2026-12-29.md)
- [Immediate river opening values and full-range convergence](solver/dcfr-adaptive-2026-12-28.md)
- [River priorities and full-range DCFR timings](solver/dcfr-priority-2026-12-28.md)
- [Accelerated river training at 512, 768 and 1,176 hands per seat](solver/dcfr-accelerated-2026-12-27.md)
- [Compact DCFR through all 1,176 flop combinations per player](solver/dcfr-compact-2026-12-27.md)
- [Starting DCFR from showdown equity on wide flops](solver/dcfr-seeded-2026-12-26.md)
- [Five river outcomes in one DCFR training pass](solver/dcfr-five-outcomes-2026-12-25.md)
- [DCFR training costs and the five-second budget for 128 hands](solver/dcfr-training-cost-2026-12-23.md)
- [DCFR traversal cost, unchanged strategies and browser timings](solver/dcfr-traversal-2026-12-20.md)
- [River evaluation, full-solve timings and sampling trials](solver/dcfr-river-checks-2026-12-22.md)
- [Parallel flop training and batched 256-hand browser measurements](solver/dcfr-parallel-2026-12-22.md)
- [Batched river training, browser measurements and strategy storage](solver/dcfr-batched-2026-12-21.md)
- [Paired river traversal and 128- and 256-hand browser measurements](solver/dcfr-extended-2026-12-21.md)
- [Sustained DCFR timings and exact check intervals](solver/dcfr-sustained-2026-12-20.md)
- [64- and 128-hand DCFR measurements](solver/dcfr-wide-2026-12-19.md)
  compares fresh browser workers, memory budgets and exact qualification.
- [Dense traversal and all-in runouts](solver/dcfr-runouts-2026-12-19.md)
  records 32-hand browser timings, best responses, memory and replay checks.
- [Batched showdowns and weighted flop training](solver/batched-showdowns-2026-12-18.md)
  compares the 32-hand benchmark and additional boards at the Standard target.
- [Wide terminal payoffs](solver/terminal-payoffs-2026-12-18.md) reports
  native costs by reach density, browser flop timing and scalar river checks.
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

That documentation cleanup preserved machine-readable protocols, audit JSON,
accepted catalogs/manifests, model files, source, tests and immutable serving bytes.
M7's later, separately verified code retirement is documented in
[architecture](solver/architecture.md#adjacent-modules-and-retired-paths); its
pre-retirement recovery commit is `7637139f13f51b2091d103e1d338e1c75bd2da0c`.
A historical report's test results are not evidence of a new verification run.
