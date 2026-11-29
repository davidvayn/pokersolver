# Retained solver research findings

Consolidated 2026-11-29. These are lessons and provenance pointers, **not a new
experiment queue**. The [implementation plan](general-postflop-implementation-plan.md)
is the forward direction. Exact dated narratives remain in Git at `10cf425d9`;
tracked machine-readable audits/protocols remain in their original locations.

## Strategy quality and measurement

- **Different games require different claims.** A conditional root gain in bb/
  spot, local deviation in bb/decision and full-game exploitability in bb/hand
  cannot be substituted for one another. Frequency stability, coverage, RMSE and
  teacher fit do not independently certify equilibrium.
- **Evaluate the policy actually served.** Freeze its information-set rows at
  their original beliefs; an attacking response cannot reveal a changed range
  to its opponent. Use actual betting/showdown payoffs, not a learned cutoff
  value as terminal truth. The [live benchmark](live-solver-nash-2026-11-17.md)
  preserves the exact method and completed receipts.
- **More computation sometimes helps, but not every routing change does.** In
  the [matched turn test](matched-turn-2026-11-17.md), changing only BB turn
  updates from 2 to 32 reduced mean conditional NashConv by 29.2% on the original
  three cases and 26.6% on three fresh boards. Cold turn medians rose from
  3.158 to 8.332 seconds and 3.191 to 11.317 seconds. A two-update joint policy
  deployed for both seats worsened all original cases. Neither arm was promoted;
  the full flop sweep was explicitly skipped. These are not browser p90 timings.
- **A strong subgame is not automatically a strong full hand.** Independently
  substituting street policies or fitting a student to a better teacher can
  change entry beliefs and opponent incentives. Preserve joint policies and
  evaluate any eventual C composition separately.

## Failed depth/learning approaches worth remembering

| Observation | Retained consequence | Detailed evidence |
| --- | --- | --- |
| 50bb/100bb candidates failed their release audits | Keep full-hand depths inactive; accepted saved studies do not qualify them | [Depth release audit](depth-release-audit-2026-10-14.json) |
| Direct historical averages already disagreed across seeds; compression was not the sole issue | Another distillation pass alone was not a justified repair | [Target/stability audit](depth-target-repair-audit-2026-10-18.json) |
| A 24-round retained-regret alternative worsened both seed local-response point estimates; its interval did not establish population regression | Reject that tested configuration, not every possible retained-regret algorithm | [Target/stability audit](depth-target-repair-audit-2026-10-18.json) |
| Explicit card-arrival memory corrected recall but did not fix cold-pilot stability | Keep correct information sets; do not merge histories to improve an agreement score | [Card-memory audit](card-memory-and-label-audit-2026-10-19.json) |
| More regret fitting improved training errors while held-out errors worsened in all four replay fits | Separate optimization budget from generalization/noisy-target problems | [Home-learning audit](home-learning-repair-audit-2026-10-20.json) |
| GPU prior inference and native traversal inference differed materially | Check actual serving arithmetic and artifact identity, not only framework-local fit | [Home-learning audit](home-learning-repair-audit-2026-10-20.json) |

The last two diagnostic sequences did not satisfy their conditional 100bb/long-
run activation preconditions. Their implementation fixes and negative findings
are not evidence that the rejected weights should be served. These were bounded
comparisons, not proofs of why every neural approach must fail.

## EV labels and confidence

- Historical training-policy returns are not automatically labels for the frozen
  average policy. Bind means, action values and uncertainty to the exact policy,
  game, ranges, evaluator and numerical representation they describe.
- Sampling SE, estimator bias and neural approximation error are separate.
  Deterministic evaluation has no Monte Carlo SE but can still approximate badly.
- Exact terminal-action expectations and closed-branch runouts reduced measured
  variance in bounded pilots, but did not establish adequate all-action confidence
  or consistently improve cost-adjusted variance. Retain the implementation
  options; do not relabel their reduction percentages as prediction accuracy.
- Frozen-policy value refits did not produce a validated two-seed improvement at
  both depths. Source hashes, splits and rejection results remain in the
  [target audit](depth-target-repair-audit-2026-10-18.json).
- The [v103 chance-design report](../validation/20bb-v103-action-ev-variance.md)
  records why simply doubling early exact-deal cycles did not move precision
  coverage. Current preflop sampling coverage is recorded in the active manifest;
  postflop approximation remains a separate caveat.

## Reusable exact implementations and resource lessons

- Native turn/river solving already has exact card/strength marginals, lossless
  omission of root-zero/blocked rows, suit-isomorphic equity-kernel reuse and
  bounded deterministic worker reductions. These are candidates to extract, not
  evidence that the separate exact-flop path already uses all of them.
- The narrow exact-flop path retains an f64 private-pair equity table for every
  ordered board context. At full flop support its equity storage alone projects
  to about 24.75GiB. Its accumulator guard is not a total-memory bound. See the
  [plan's allocation analysis](general-postflop-implementation-plan.md#7-evidence-and-references).
- Never discard low-reach information sets or merge visible arrival histories
  merely to meet a memory limit. Exact kernel symmetries do not imply arbitrary
  range-policy symmetries.
- Checkpoint reload, freeze/export, independent checking and concurrent worker
  copies can peak above training memory. Sampled watchdogs are not OS hard caps.
  Preserve checkpoint/binary/config fingerprints and evaluate one change against
  fixed cases before making a speed or strength claim.

## Evidence retained outside Markdown

`docs/solver/reports/` retains exact-flop pilot and footprint JSON.
`preflop-solver/neural/` retains versioned experiment, freeze and response
protocol JSON; some files are directly consumed by tests and hash-chain checks.
Ignored `runs/` paths and external `pokersolver-training/` reports may be absent
on another checkout. A pointer to such a path is not a newly reproduced result.

No old training schedule, cloud launch or promotion instruction becomes active
because its historical report still exists in Git.
