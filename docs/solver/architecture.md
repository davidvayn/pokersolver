# Current architecture and runtime

Last reconciled with the checked-in code on 2026-12-14. This describes what exists and
the [general postflop plan](general-postflop-implementation-plan.md) describes
future work. The complete-postflop solver and study workflow are browser-local;
M6 reuses traversal/qualification work and exact frozen views. Its
[performance assessment](../../data/postflop/performance-m6-validation.json) keeps
heavy-tree memory refusals and latency misses explicit; full-workload timing
qualification has not passed. The [M6 follow-up](../../data/postflop/performance-followup-2026-12-07.json)
adds exact lazy f64 policy rows, an implementation-derived allocation preflight,
buffered policy hashing and bounded shared-memory chance-branch execution. It
changes neither the configured game nor the requested NashConv target. The
original M6 evidence remains historical, not silently overwritten.

Interactive studies start at **Standard, 0.5% of the starting pot**. Imports
from the weighted charts allow Standard or stricter. Custom studies can also
use Quick (2%) or Balanced (1%). Historical receipts keep their original
tolerances. Every served result passes its displayed target using complete
profile and best-response evaluations of the frozen policy in f64.
The tolerance can change the training schedule, memory layout and stopping time.
Ranges, cards, actions and rules stay fixed. Every selected layout must fit
the explicit budget. No tolerance guarantees a ten-second solve.
The [2026-12-08 timing receipt](../../data/postflop/interactive-speed-2026-12-08.json)
records the measured trade-off and retains all 24 input cases, including refusals
and the remaining slow monotone turn.

The [betting menu study](fast-postflop-2026-12-13.md) adds three opt-in
action trees independent of quality. Custom remains the default. A disposable
worker previews the legal opening actions and planned working memory. Editing
the tree invalidates the strategy. Qualification also retains up to 512 KiB
of immediate decision action values for the frozen policy. Chance arrivals
and deeper uncached decisions still use the full view evaluator.

A qualified study can run an [expanded-tree audit](expanded-tree-2026-12-30.md).
The worker keeps the original policy and solves a wider starting street on
request. It measures the gain from omitted actions for each seat and ranks
individual bets and raises. A single-size edit starts a new solve. When a
[verified menu](verified-refinement-2026-12-30.md) is available, the worker
can switch to the already qualified flop or turn reference, or a smaller
joint river menu tested against it. Activation and immediate undo preserve
Custom and restore the longest legal line. Comparison requires matching
reference game and strategy keys. The added-gain screen is separate from
solve qualification.

The worker [releases training storage](wide-refinement-2026-12-30.md) after
each solve qualifies. On eligible Standard flops it can retain a compact
regret copy for an [adaptive audit](adaptive-refinement-2026-12-30.md).
This optional Custom workflow screens first-street bet and raise sizes
before allocating the expanded tree. Compatible references reuse the base
policy and may train only the new opening branches for the first 48 steps.
Qualification and comparison always cover the entire selected tree.
Audit preflight counts the retained copy and can discard it to fit a cold
solve. Frozen averages still support exact best responses, activation,
undo and navigation. [Live solver practice](live-play.md) uses the currently
qualified worker. Full-hand Practice continues to use its pinned policy.

On eligible deep flops with 16–256 live hands per side, the worker can
[reuse exact all-in payouts during training](dcfr-extended-2026-12-21.md).
It checks the added memory before selecting this versioned schedule and
keeps the full card-by-card evaluator for qualification and navigation.
For large dense solves at Standard or tighter, the [worker schedules the
next full check](dcfr-sustained-2026-12-20.md) from the last measured gap.
The estimate cannot qualify a result. Eligible threaded Standard solves
[initialize regrets using showdown equity](dcfr-seeded-2026-12-26.md).
With 32–63 live hands on both sides the seeded path keeps f64 river math.
With 64–256 live hands per player it can
[price five river outcomes together](dcfr-five-outcomes-2026-12-25.md).
Check/check keeps f64
precision while [four wager outcomes](dcfr-batched-2026-12-21.md) use f32
SIMD lanes. All three batched schedules
[share turn jobs across flop histories](dcfr-parallel-2026-12-22.md)
and use mixed precision only for training. Qualification evaluates both
best responses in f64 and [combines terminal river fold and call
calculations](dcfr-river-checks-2026-12-22.md). Both earlier batched
schedules remain available for explicit replay with their original caps.
A new solve can return different frequencies at the same quality target.

The worker uses [selective river averaging](dcfr-selective-2026-12-29.md) on
the [compact DCFR layout](dcfr-compact-2026-12-27.md) for two classes of games.
One is a Standard flop with more than 256 live combinations on either side,
at least 64 per player, threads, stacks at least ten times the pot, ten
million projected cells, all-ins enabled, no raises and one ordinary river
bet per player. The other is the one-raise chart tree described below at
Standard or tighter quality. This tree can use the general packed traversal
even at low stack-to-pot ratios and with uneven ranges. The worker checks the
compact layout against the selected budget even when the dense layout
would exceed it. Training keeps 16-bit regrets and average masses with
separate scales. The original selective schedule prioritizes turn jobs by
estimates of the gain from deviating on the river. Raised charts with
global all-ins and more than half a pot behind first try
[selective turn updates](dcfr-active-2026-12-31.md). During
updates 45–119, a low-reach flop line can defer one update for alternating
turn cards. Every combo remains represented. The final profile and both
best responses evaluate all legal continuations in f64 without consulting
the training cache. If the cache exceeds the budget, the worker can use
[cycle or selective training](postflop-core-contract.md) on the same game.
Single-raised charts with explicit shove targets keep cycle or selective
training because turn deferrals slowed convergence on the wide games.
Cycle and active group up to nine strategic flop histories by turn card.
Eligible cached flop all-ins share the same queue.
During updates 2–43 the worker rotates new average contributions among
three groups of eligible river subtrees. The other two groups retain their accumulated
mass with its usual discount. The rotation ends at 44. Active training
compensates for a deferred contribution on the next refresh.
The cycle schedule also accelerates rivers with an all-in raise or only a
shove among legal bets. At deep stacks it scales the initial regrets on
later streets relative to the starting pot. The schedules retain the
[adaptive opening rule](dcfr-adaptive-2026-12-28.md) on eligible openings.
The compact, [accelerated](dcfr-accelerated-2026-12-27.md),
[priority](dcfr-priority-2026-12-28.md) and adaptive versions remain available for
explicit replay. Full f64 qualification, hashing and navigation read
the same normalized strategy. On the measured 100 BB tree, selecting 2 GiB
allows every legal flop combination for both players. Larger betting
trees can still exceed the budget.

The [deep-turn river-size study](river-sizes-2026-12-14.md) found that no
single added river wager consistently met both omitted-action screens across
the tested boards. The public menus remain unchanged.

The [exact execution follow-up](../../data/postflop/exact-speed-reconstruction-2026-12-08.json)
adds structural-zero blocker proofs and reuse of root action EVs from the same
qualification walk. Frozen policies and requested quality are unchanged. The
latest single browser pass qualifies 18/24 cases, with 17 under ten seconds;
six layouts still refuse and the monotone turn takes 37.8s. Test-only safe
reconstruction and multi-valued-leaf pilots are **not** a production CFR-D
implementation, new user model or general memory/latency certificate.

The [matched native continuation pilot](../../data/postflop/continuation-comparison-2026-12-08.json)
selects structured safe reconstruction for further work. Native-only examples
now regenerate one river from compact CFV/untouched-policy summaries, with
identity checks and full original-game response tests. The complete-menu
adapter remains a comparator. Neither adapter is wired to the website; the
pilot's forced-check turn trunk and check/all-in river grid do not establish a
general turn/flop solver or source-free CFR-D training.

A separate **native source-free CFR-D research adapter** now starts with empty
trunk regrets and exact terminal payoffs, streams disposable river solutions,
and reconstructs both seats from a hash-pinned trunk/CFV recipe. Its default cut
precedes river chance, with all future cards retained. Approximate child-profile
values train regrets; conservative CBR envelopes protect reconstruction. Weighted
trunk averages and safety summaries use identical discounts. This is a measured
algorithm variant, not a new general convergence proof or an activated backend.
The [native reproduction contract](../../postflop-core/README.md#native-source-free-cfr-d-pilot)
states its small exact-support fixtures/caps and original-game quality checks.
General recursive cuts, an oversized-game allocation ledger, practical latency
and native/browser serving qualification remain required. Neither Practice nor
saved studies nor the public solver is routed to this research adapter.

The native adapter additionally offers an opt-in **sequence-form training-child
solver**. It computes both realization plans using one bounded primal/dual LP,
repairs zero-own-reach play and accepts only responses meeting the unchanged
counterfactual gate; rejected answers fall back to the original full DCFR child.
Legacy DCFR recipe identities remain valid; new recipes pin the child method.
Final reconstruction is unchanged. [Matched evidence](../../data/postflop/cheaper-children-2026-12-10.json)
shows cheaper native solves, but flop NashConv can be worse at equal trunk
updates. A [benchmark-only wall controller](../../data/postflop/equal-wall-2026-12-11.json)
now spends that saving on additional whole trunk updates, with identical total
allowances and validation reserves for each matched pair. It preserves all
quality gates, records unused time/overruns and excludes timing from recipe
identity. This does not activate a browser backend or resolve the original
24-workload resource/quality gaps.

Under a 90s allowance the dry flop passes all native gates with LP children
(0.009255bb NashConv, 375 updates, 86.57s) while DCFR fails (0.037780bb,
99 updates, 84.22s). The paired flop still fails: a common-12s-reserve repeat
gives LP 0.011367bb versus DCFR 0.098277bb, both within 90s. The original paired
LP 8s-reserve run's 0.27s overrun is also retained as a failure. These are
two-holding/seat conditional games, not full-hand exploitability or broad-range
browser qualification; the 0.010bb target and all safety gates are unchanged.

The [fixed-512-update follow-up](../../data/postflop/sequence-flop-validation-2026-12-12.json)
now passes every quality/safety gate on that paired flop twice, with identical
0.007414bb NashConv and frozen recipe. It takes 96.72/100.09s, so the earlier
90s allowance and browser latency goal are not passed. The same frozen settings
pass NashConv on three preselected fresh flops; two pass every safety gate.
With DCFR recovery the high-card rainbow flop fails gadget/CFV-excess checks despite
essentially exact training-child responses. This separates a remaining recovery
blocker from trunk convergence; it does not certify general safety or serving.
All thresholds/caps, the existing public backend and accepted artifacts remain
unchanged. Native pilot fixture additions affect no portable WASM source.

The [December 14 native recovery study](cfrd-recovery-2026-12-14.md) reproduces
the four gadget misses and 58 per-hand misses on that exact frozen trunk.
Checked sequence-form recovery clears both sets of failures. An independent
traversal verifies both seats, all 245 cuts and the resulting 0.008685bb
NashConv. Bounded reuse of river geometry and payoffs cuts the complete
high-card process from 93.39s to 58.25s. Dense DCFR takes 0.62s on the
same game and remains the solver for games that fit.
The [native child reuse follow-up](cfrd-recovery-2026-12-14.md#reusing-identical-river-solves)
reuses checked results only on exact reach and payoff matches. It reproduced
all nine frozen strategies and reduced the high-card process to 7.29s.
Three of five small flops still took over ten seconds.

## Distinct strategy paths

| Path | Callers | Execution and scope |
| --- | --- | --- |
| General postflop solver | `/solver` default study and `/practice/live` | Complete postflop DCFR from a configured flop, turn or river. A qualified WASM worker serves the study, live hands, updated ranges and per-decision EVs. |
| Live policy/resolver | `/solver` existing full-hand study, full-hand `/practice` | Pinned experimental 20bb policy; native Rust child process behind Next.js |
| Accepted saved studies | `/practice/spots` | Complete conditional games solved offline; browser loads immutable policy data |

Sharing hand rules does not make these strategies equivalent. Library expansion
does not improve the live policy, and accepting a 100bb conditional study does
not activate a general 100bb full-hand model.

## Live postflop hands

[Deep heads-up setups](deep-heads-up.md) provide 100 and 200 BB weighted
starting ranges for the postflop worker. Solver and Live Practice default to
**Adaptive + raises**. The setup worker selects a second opening bet and
a regular raise size per seat for the flop. It preserves Compact's 33%, 50%
and 75% openings and opening shoves. The single-raised tree limits shove
raises to the flop and uses a 4 GB budget. Other expanded pots also allow
shove raises on later streets and start with 2 GiB. The worker directly solves
and checks the selected expanded game. Auditing deviations beyond that menu
is a separate operation. **Compact** and existing setup requests without
`expanded: true` retain the original raise-free game.
Both seats keep every positive-weight
combination after board removal. The range editor groups complete classes
only when every surviving weight agrees. River evaluation can reuse a score
for equal ranks and identical flush possibilities, and it computes compact
all-in outcomes once per strength group against opposing holdings. Private
blockers, reach and strategy rows remain combo-specific.
A separate local worker can process
public action histories for one opponent. The general Solver and Live Practice
can also replay a frozen policy to measure one decision across qualified
checkpoints. The 20 BB native runtime and accepted studies retain their own
identities.

The [live trainer](live-play.md) runs on a qualified `PostflopStudy`.
The same worker handles `live` requests alongside study navigation. Its
`LivePlay` controller holds the private deal and a separate cursor into
the frozen tree. `end-live` drops the hand and preserves the qualified
policy. The UI receives public state, the hero combo, action feedback
and range weights. The opponent combo is included only at showdown.

## Existing full-hand Solver and Practice

This section describes the preserved **existing full-hand study**, not the
default general postflop tab. The general tab's independent inputs and worker
never call the old resolver or reinterpret its qualification.

```text
SolverStudyWorkspace / useSolverStudy       Practice page
                  \                         /
                   shared rules and actions
                  PracticePolicyClient
                  /api/practice/resolve
                  practice-solver-process
                  native PracticePolicyEngine
```

- Rules: `lib/practice-engine.ts`; modeled actions: `neuralLegalActions` in
  `lib/neural-policy.ts`; public study replay: `lib/solver/study-engine.ts`.
- The study starts at standard equal-stack blinds and replays modeled public
  actions. Users choose board cards and available depth; it is not an arbitrary
  starting-range/pot/stack solver. Native replay checks the transported state.
- Changing board cards retains the editable action trajectory. Missing board
  cards pause replay; explicit branch changes, Back and Reset rewind the line.
  Range review never invents an unknown private showdown winner.
- `lib/practice-policy-client.ts` handles the pinned model; the server wrapper is
  `lib/server/practice-solver-process.ts`. Native inference/resolving lives in
  `preflop-solver/src/blueprint/neural.rs` and its supporting modules.
- Public study currently adapts to dealt-hand transport. Both live solvers use
  the pure `NodeStrategy` display types in `lib/solver/strategy.ts`; this read
  model neither trains a policy nor implies common qualification. TypeScript
  and Rust still have separately implemented rules;
  parity checks are necessary when either changes.

### Pinned experimental model

The authority is [the activation manifest](../../data/practice/full-hand-manifests.json),
not a dated training report. Its current version is
`hu-20bb-v102-consensus-continual-resolver-experimental`, active only at 20bb.

- The native runtime loads four losslessly compressed, hash-pinned components:
  v57 networks, v102 range policy, v104 preflop values, and a v91 continuation
  value network. The manifest contains exact filenames, decoded hashes, feature
  schemas, sizing grid and DCFR settings.
- Each postflop street uses two updates and resolves **BB/actor 1 only**. BTN/
  actor 0 uses the learned policy. Safe river resolving is not enabled. An
  internal bilateral solver score would describe a different served policy.
- Full-game exploitability is explicitly deferred, not passed. Cross-seed
  agreement is reproducibility evidence, not equilibrium proof.
- Canonical preflop sampling-error coverage is 95.239% at 0.02bb standard error.
  That does not calibrate learned postflop continuation error; those EVs remain
  approximate and low-confidence. Missing values remain unavailable.
- Practice grades **frequency matching**, not EV optimality. The served 22 opening
  row, for example, folds 44.1018% while the continuation estimator favors calling
  by 1.2712bb over folding. These exact values also exist together in the pinned
  v104 artifact; the observed reversal is not an action-label/display swap.
  Finite training and biased approximate continuation values can disagree;
  sampling SE does not cover that bias. Feedback flags material disagreements,
  labels the highest *estimated* EV separately, and propagates comparison
  uncertainty even when the chosen fold payoff alone is certain. Neither mix
  nor EVs are rewritten to force agreement. Fixing the strategy itself requires
  separately validated training/re-solving, not a feedback presentation change.
- The recorded losslessly compressed component footprint is 42,853,624 bytes.
  These are embedded files, not millions of database documents.
- The historical [v102](../validation/20bb-v102-cross-seed-consensus.md) and
  [v103](../validation/20bb-v103-action-ev-variance.md) reports record earlier
  checkpoints. Their then-inactive status is superseded by today's manifest;
  their historical measurements have not been relabeled as current validation.

Preserve component identities and fail-closed behavior. Do not turn an absent
model/shard into uniform play, fabricated EVs or a graded interrupted decision.

### Runtime and deployment constraints

`npm run dev`/`npm run build` compile the native binary. The live resolver needs
a Node host permitting child processes and local read-only model files; it is
not browser-only or an Edge-runtime solver. Build tracing must retain those
files, and `practice:verify-resolver-artifacts` / `practice:verify-resolver-build`
check the respective identities. No permanent AWS credentials belong in the
browser. DynamoDB is optional infrastructure for a different static shard path.

The production process wrapper bounds workers, queues and caches. Limits are
operational safeguards, not evidence of ten-second solving or a 2GB total-process
guarantee. Current React study caches are not resumable training sessions.

## Accepted saved studies

Source definitions and catalogs live in `data/solved-spots/`; immutable output
lives in `public/models/solved-spots/`. The native saved-game solver uses exact
private cards, declared ranges and a complete joint continuation policy. Small
river/turn games are JSON; flops use lazy binary shards with a bounded cache.

See [the playback/verification contract](solved-spot-library.md),
[binary format](flop-shards.md), and [acceptance ledger](accepted-solutions.md).
There is no online solve, neural leaf or database lookup during this playback.

## Adjacent modules and retired paths

- M7 removed the uncalled one-street `lib/solver/client.ts`/`worker.ts`, their
  action-tree navigator/workspace and uncalled range-editor wrapper, standalone
  `wasm/` crate and generated `lib/solver/pkg/`/`public/wasm/` assets.
  Caller checks found no route or script
  using that engine. The only live consumers of its module were display types
  and number formatting, now in `strategy.ts` and `format.ts`. Its Settings
  diagnostics toggle had no live consumer and was removed with its exclusive
  styling; general-solver NashConv, EVs and runtime diagnostics remain visible
  in their workspace.
- The last pre-retirement commit is `7637139f13f51b2091d103e1d338e1c75bd2da0c`.
  Recover source or generated bytes with `git show 7637139f1:wasm/src/lib.rs`
  (or another exact historical path); no parallel source archive is maintained.
  The evaluator's historical attribution to that source is retained in the
  canonical core. Ignored old build caches may remain locally but are not used.
- `lib/solver/architecture.test.ts` guards retired imports/worker URLs/assets and
  the pure display-type seam. Live workspaces replace obsolete synthetic UI
  coverage; current engine, rules, navigation and artifact regression tests stay.
  COOP/COEP headers are unchanged; retaining them does not imply browser threads.
- `lib/cards.ts` defines shared card/range identity; `lib/evaluator.ts` and
  `lib/equity/` are independent poker-domain checks and computations.
- Curated preflop charts and the separate push/fold corpus are not full-hand
  policies. [Push/fold provenance](../../preflop-solver/artifacts/README.md)
  documents the sampled-equity limitation.
- `lib/practice-history.ts` stores local IndexedDB history. AI analysis is a
  separate Edge route; browser-supplied keys are forwarded for that request only.

## Portable postflop core and migration

[`postflop-core`](../../postflop-core/README.md) is a portable Rust crate
for arbitrary postflop roots, weighted exact ranges, configurable betting,
integer-chip transitions, rake-free settlement and bounded memory preflight.
The [original initializer](learned-policy.md) and [history and range
model](conditioned-policy.md) use bundled action tables at startup.
Rules, payoff evaluation and best responses remain model-free. The
separate pinned full-hand policy does not supply labels.
Its native and web-WASM adapters share versioned TS schemas and parity fixtures.
M1 inspection remains policy-free; M2–M4's `river::RiverSolve` / `RiverSession`
provide complete policies from any postflop street, frozen qualification
and chance-aware views. The UI seam is
`RiverWorkspace`; `lib/postflop/session.ts` owns editable study/session state,
line retention and recovery behind the `PostflopStudy` interface. The transport
in `client.ts` / `worker.ts` owns cancellation, progress and immutable identities;
`protocol.ts` validates the actual messages before UI consumption. See M3–M5 in
the contract for chance, memory and workflow semantics.
Card-independent betting geometry
and identical board-set terminal kernels are shared; ordered public histories
and policy rows remain distinct. The explicit flop example changes inputs only
when selected and preserves the accuracy target. Oversized configurations refuse
the declared budget instead of pruning. M5 adds minimum-bet/unlimited-raise
controls, explicit revised-game sizing, verified-prefix replay, future-card
replacement and board-correct terminal review. The old full-hand UI is loaded
only when its mode is selected; it is not a dependency of a general solve.
M6's repeated measurements and retained misses are recorded in the performance
assessment linked above; completing M7 does not resolve those resource limits.

Native `cards` and `evaluator` now live in that pure crate. `preflop-solver`
re-exports their existing module APIs without changing the mathematics. The
independent TypeScript evaluator/rules, active model components, immutable
saved-study bytes and M6 portable WASM identities are unchanged. Active generated
assets live in `lib/postflop/pkg/`, with source/output SHA-256 provenance.

The new `GameSpec -> SolveSession -> StrategySnapshot` flow must coexist with
these paths until its own checks pass. Keep accepted artifacts and old full-hand
Practice usable. Introduce browser-local mathematics incrementally; do not
silently replace one game, EV convention or qualification claim with another.
