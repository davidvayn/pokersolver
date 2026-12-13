# General postflop solver: implementation plan

Date: 2026-11-26 (America/Los_Angeles).

Status: **M0–M7 implementation/assessment complete, with documented performance
misses; full-workload timing qualification has not passed**. On 2026-12-06 the user
authorized M7 consolidation/retirement. On 2026-12-05 the user
authorized M6. On
2026-12-04 the user authorized M5 and commit/push. On 2026-12-03 they authorized
M4. On 2026-12-02 the user authorized M3.
On 2026-12-01 the user authorized
M2 implementation and commit/push. On 2026-11-30 they authorized M0/M1 while preserving Practice and
saved studies. Documentation cleanup was approved on 2026-11-29. See the
[frozen core contract](postflop-core-contract.md) for M0 fixtures, reference-host
facts, betting/EV conventions and the prespecified 24-case timing matrix.

This is the forward plan for the newly agreed general study tool. Older neural,
rake and experiment plans are historical context, not parallel work queues.

## 1. Product contract

Build **B: a general two-player NLHE cash postflop study tool** first. Keep
**C: fast full-hand play** as a later consumer of its game and strategy interfaces.
Supporting C does not authorize another neural-training project during B.

- Users supply weighted private ranges, a flop/turn/river board, pot, stacks,
  valid current betting state, and supported action sizes. No new trained model
  is required merely to change stack depth.
- Solve the complete configured continuation through the river. Let users explore
  every modeled action and legal future public card, action by action.
- Initially expose up to three configurable regular sizes plus all-in, with
  seat/street-specific configuration. Do not bake that UI default, particular
  sizes or the old one-raise restriction into the solving mathematics.
- An added off-tree action revises the game and requires an explicitly revised
  solution; never pretend the old solution already covers it.
- Prioritize correctness, then waiting time, then memory efficiency. Aim for
  ten-second fresh solves and substantially faster navigation of completed ones.
- Browser-local WebAssembly workers are the public execution target. The same
  portable Rust mathematics must run natively for independent checks and profiling.
- First establish rake-free correctness. Give betting rules and payoff rules
  separate interfaces so later rake support does not require a second engine.
- Preserve the current UI, accepted solved-spot bytes/readers, validated drills,
  and existing experimental 20bb full-hand Practice during migration. Keep that
  old policy's actual qualification status honest and separate from new results.
- Full multiway games, tournament/ICM solving, general preflop solving, cloud
  infrastructure and new full-hand model training are outside this phase.

Two-player postflop pots can use ranges originating from heads-up or six-max.
The initial model does not infer folded players' hidden-card distributions or
silently claim to account for bunching.

## 2. Acceptance and reporting

### Strategy quality: the primary gate

For the **frozen strategy of the configured conditional game**, calculate:

`NashConv = sum over players [value of their information-set-consistent best response - their strategy-profile value]`.

- Default qualification: **NashConv <= 0.005 * starting pot**, in the same bb units.
  Examples: 0.05bb for a 10bb pot; 0.50bb for a 100bb pot.
- Offer an explicitly stricter target; record the requested and attained targets
  in each result. Do not lower either silently to meet a timer.
- Report NashConv in bb per configured spot and as a percentage of starting pot,
  together with both individual response gains.
- For rake-free two-player constant-sum games (zero-sum after a baseline shift),
  report **exploitability = NashConv / 2**
  as a secondary readout, not a second independent acceptance gate.
- Once rake is supported, evaluate each player's actual payoff and retain the
  unhalved NashConv definition. Do not assume zero-sum CFR guarantees or the
  half-NashConv convention automatically carry over to variable rake.
- Qualification applies to the declared ranges, chance model and action tree,
  not unrestricted Hold'em or full-game bb/hand exploitability. A root-weighted
  bound is not a pointwise bound on every rare or off-policy continuation.
- Existing accepted saved studies retain their original absolute gates and
  immutable identities. Do not retroactively requalify them under a looser target.

Rules, legality, accounting, probability validity, information-set consistency,
and numerical EV checks remain mandatory. NashConv is not a substitute for those
checks. Freeze and evaluate the actual representation users consume, including
any normalization or quantization, rather than only a higher-precision ancestor.
Action EVs describe continuation under that frozen policy, not optimal-play labels.

### Waiting time: a measured goal, not an assumed capability

- Target **<=10 seconds for at least 90% of repeated fresh-result runs for each
  declared benchmark configuration on the user's Mac**. Do not hide a slow flop
  configuration behind aggregate results from fast rivers or cache hits.
- Include input preparation, worker startup/initialization when needed, tree
  preparation, training, required quality checks, and delivery of the usable
  decision. Publish the precise timer boundaries and asset-loading conditions.
- Report cold-start, warm-worker fresh solves and cached navigation separately.
  A cached answer is not evidence that a fresh solve meets the target.
- At ten seconds display **"Solver is taking longer than usual"** and continue
  automatically. A time warning does not cancel the job or mark it solved.
- Keep progress and explicit cancellation available. Errors, replacement jobs,
  component cleanup and cancellation must release actual computation, not just
  suppress a stale callback.
- The performance promise is initially Mac-specific. Other devices can work with
  conservative budgets without receiving an unsupported ten-second guarantee.

### Memory: a soft ceiling goal

- Aim below **2GB total solver working memory**, not merely regret-array size.
  Measure working arrays, caches, worker copies, temporary allocations, and peak
  overlap while freezing, evaluating and decoding results.
- This is a strong goal, not an absolute user prohibition on larger jobs. Estimate
  and disclose over-goal configurations; support an explicit bounded budget for
  larger jobs rather than silently allowing unbounded growth.
- Use conservative defaults and user controls when hardware information is absent
  or imprecise. Browser device-memory hints do not reveal reliable free RAM.
- Track controlled allocations and native/browser process measurements separately;
  WebAssembly linear-memory size alone is not total physical memory consumption.
- Offer explicit tree adjustments when a job cannot fit. Do not silently remove
  range combinations, change sizes, prune actions or alter the game.

## 3. Architecture and interfaces

The main flow is:

`GameSpec -> SolveSession -> StrategySnapshot -> action-by-action study/practice`

Names below are proposed implementation seams, not existing interfaces or a
mandate for a large generic framework.

### Game specification and rules

- Version the game schema and canonical game fingerprint. Preserve repository
  card encoding (`rank * 4 + suit`) and canonical combo keys across Rust and TS.
- Accept exact-combo weights, including suit-specific weights and zero-support
  hands; remove public-card blockers, normalize explicitly and reject a starting
  distribution with no compatible private deals.
- Declare the joint starting distribution: the supplied seat ranges conditioned
  on exact card compatibility, not arbitrary hidden correlations.
- Represent pot/dead money, stacks behind, current wagers, actor, minimum full
  raise and reopening status without inventing a fictitious preflop history or
  private placeholder cards. Support valid fresh-street and facing-bet roots.
- Specify whether each pot field includes live wagers, and canonicalize the total
  starting pot used by the quality gate without double-counting current bets.
- Specify chip precision, rounding, duplicate/clipped-size handling, uncalled
  returns and heads-up effective-stack accounting before relying on them.
- Define EV reference points explicitly. New study EVs can be incremental from
  the study root; legacy artifacts retain their original-hand EV convention.
  Include the basis in result metadata and adapt deliberately at the UI seam.
- Keep betting-tree configuration and payoff calculation separate from traversal
  and regret updates. Keep rules consistent between exploring and solving a game;
  retain an independent rules/evaluator path as a test oracle.

### Portable solving mathematics

- Extract a focused Rust module without neural-model loaders, training filesystem
  concerns or UI state. Native and WASM adapters use the same implementation.
- Start with the established exact-card, average-policy DCFR approach and reusable
  efficient evaluator/turn-river kernels. Check the algorithm on small games and
  against independent responses before pursuing speed.
- Avoid retaining a dense private-pair equity matrix for every ordered board.
  Use compact hand-strength/card marginals, bounded reusable kernels and explicit
  memory accounting. Do not just lift the narrow-flop support caps.
- Use contiguous storage and reusable scratch buffers. Evaluate f32 or scaled
  integer storage through numerical and response-gain checks before accepting it.
- Cache only genuinely identical continuation computations. Include board,
  exact ranges, wagers/stacks, betting and payoff rules, and relevant versioning
  in identities; distinguish an equity-kernel cache from a strategy cache.
- Apply suit symmetries only where the computation and any required range symmetry
  justify them. Preserve distinct histories and information sets where players
  can distinguish them; never merge turn/river strategy states just because a
  terminal board has the same unordered cards.
- Parallelize independent work with bounded workers and deterministic test modes.
  Do not multiply memory by cloning whole game trees per worker.
- Do not use learned leaves, separately grafted street policies or the old neural
  model as an undisclosed substitute for a complete configured B solution.

### Solve session and frozen strategy

- Use versioned messages for start, progress, cancellation, completion and error.
  Every response identifies its job and game fingerprint; stale jobs cannot
  update or consume the resources of a replacement indefinitely.
- Run computation in bounded steps so progress, quality checks and cancellation
  remain responsive; do not inherit the legacy synchronous worker's timeout-only
  behavior or the exact pilot's hard ten-minute export deadline.
- Publish a qualified immutable snapshot with game identity, average policy,
  legal actions, range/EV conventions and attained quality. Partial results, if
  inspectable, are clearly unfinished and not graded as a qualified answer.
- Explore descendants of that pinned strategy with correct posterior ranges and
  exact public chance. Do not re-solve independently at every click by default.
- Edits preserve the visible study line where meaningful, but revise game identity
  and invalidate affected results. Old results remain tied to their old inputs.
- Reuse current accepted artifact readers through explicit adapters. Do not
  overwrite accepted artifacts or silently reinterpret their formats.
- Keep future full-hand C consumption possible through the game/strategy seam.
  Do not build a speculative universal neural/plugin framework now.

## 4. Sequential implementation milestones

A checked task means its stated behavior and evidence exist; a compile alone
is not acceptance. M0 records reference outcomes, not new strategy qualification.

### M0. Freeze the contract and reference workload

- [x] Record the current Mac CPU, RAM, OS, browser, build and thread settings.
- [x] Map live callers, active model dependencies, accepted artifact readers and
      generated files before moving or deleting anything.
- [x] Commit versioned fixture specifications, canonical inputs, expected rule
      outcomes, numerical tolerances and the prespecified timing matrix.
- [x] Separate fast exhaustive correctness fixtures from performance/stress jobs.
- [x] Record small existing reference outputs without rerunning the cancelled
      full-flop live-policy benchmark or starting another neural campaign.

Exit: reproducible contracts and fixtures; no user-facing behavior changes.

M0 evidence: `data/postflop/*-v1.json`, independent legacy-engine traces and
registry SHA-256 guards in `lib/postflop/reference.test.ts`; eight focused cases
and standalone TypeScript checking pass. The full regression suite was run again
at the M1 checkpoint. No latency/convergence result is claimed from these traces.

### M1. Extract the game specification and portable module

- [x] Implement and validate independent root state, exact weighted ranges,
      canonical identities, betting configuration and rake-free payoff rules.
- [x] Separate reusable native mathematics from blueprint/training dependencies.
- [x] Establish native/WASM parity fixtures and shared message/result schemas.
- [x] Add memory estimation and allocation instrumentation before broad trees.
- [x] Keep the active old runtime and immutable corpus unchanged.

Exit: one small rules/solving module runs identically through native and WASM
adapters; invalid games fail explicitly rather than being repaired silently.

M1 evidence: [`postflop-core`](../../postflop-core/README.md) implements validation,
rules, settlement and bounded preflight, with versioned TS/native/web-WASM
adapters. `npm run test:postflop-core` passes 16 Rust and 42 TypeScript checks,
including all 24 workload preflights; repeated generated builds are byte-identical.
The legacy native suite passes 510 tests (62 intentionally ignored); `npm test`
passes 551 (53 skipped), with the additional generated-provenance test covered
by the focused suite. Type checking, production build, all 37 artifact re-imports
and four real resolver integration cases pass. Isolated headless Chrome checks
preserve saved-hand and full-hand flows, responsive layouts and error-free requests.

At M1 these were foundation/regression checks, not strategy qualification. Inspection replies
explicitly say `policyAvailable: false`; the memory census is a projection,
not permission to allocate a tree or evidence of a sub-2GB solve. NashConv,
complete-policy solving and worker sessions were added in M2 below. Complete
turn/flop solving and repeated ten-second qualification remain later work.

### M2. Complete a river vertical slice in a worker

- [x] Solve both players' complete river betting game from user-supplied inputs.
- [x] Freeze the average policy and measure information-set-consistent NashConv.
- [x] Independently check terminal values, action EVs and every modeled branch.
- [x] Implement progress, explicit cancellation, job identity and overrun warnings.
- [x] Browse the qualified result action by action through the existing UI shell.

Exit: one end-to-end browser study, then broad weighted river ranges, passes
correctness and numerical gates with measured memory and latency.

M2 evidence (2026-12-01): [`river-m2-validation.json`](../../data/postflop/river-m2-validation.json)
records all eight frozen river games passing the 0.5%-of-pot NashConv gate and
exact native/WASM snapshot parity. The compact terminal kernel has a full-range
pairwise oracle; an independent TS evaluator checks both responses, every action
EV/history, posterior reach and terminal conservation on a bounded weighted game.
The portable suite passes 18 Rust and 58 TypeScript tests including the eight
pilots. Legacy Rust passes 510 tests (62 ignored), the four real resolver checks
pass, and production compilation plus all 37 saved-artifact checks pass.

The full `npm test` run had 557 passes and one pre-existing exhaustive flop EV
case timing out under concurrent compilation/benchmarks. That exact case passed
alone in 59.6s with the original 120s timeout/tolerances: all 558 cases passed
across those runs; 63 opt-in cases were skipped. No numerical gates were loosened.
Deterministic generated-asset rebuilds match. Headless Chrome exercised custom
inputs, every river action type, retained legal lines after edits, combo/keyboard
inspection, terminal review, true cancellation (worker count 1→0), mode cleanup,
responsive light/dark/reduced-motion layouts, saved playback and full-hand Practice.
A stricter full-range run warned at ten seconds and qualified automatically at
17.63s without changing its 0.1%-of-pot target.

Timing remains unqualified: one fresh-policy pilot per case, under contention,
excludes browser startup/delivery. The final deep-full pilot took 12.1s; M6 must
measure clean repeated browser results and whole-browser peak memory. M2 does
not certify unrestricted actions, complete turn/flop games or full-hand play.

### M3. Extend to a joint turn-to-river game

- [x] Train and qualify one policy covering all modeled turn/river continuations.
- [x] Verify chance normalization, card removal, all-in runouts, posterior ranges
      and both seats' actions, including consecutive actions across streets.
- [x] Reuse exact compact kernels and bounded workers without hidden leaf models.
- [x] Exercise narrow, broad and full legal range support; compare native/WASM.

Exit: accepted complete turn games, with every branch checked on bounded
fixtures and no independent river-policy stitching.

M3 evidence (2026-12-02): [`turn-m3-validation.json`](../../data/postflop/turn-m3-validation.json)
pins the generated artifact and eight qualifying turn-game pilots, including
six unchanged prespecified roots and two explicitly smaller betting grids.
Every pilot has identical native/WASM frozen snapshots. The independent pairwise
oracle checks every history/action EV, both responses, exact chance probabilities,
posterior weights and conservation on a bounded weighted turn game. Additional
tests cover full-support chance, fixed-deal 44-card runouts, all-ins without fake
betting, folds without runouts, same-seat cross-street actions, trajectory recall,
batch determinism and invalid events/identities. All eight river regressions
still qualify. Focused validation passes 18 Rust and 73 portable TS checks across
the core, river and turn runs; legacy native validation passes 510 (62 ignored).

The UI exposes separate turn/river sizing grids and river selection within one
pinned session, preserving the completed line and combo inspection. Isolated
headless Chrome checks cover desktop/mobile light/dark and reduced motion,
keyboard access, true cancellation, unchanged old study/Practice, saved playback,
and continuation navigation without another solve. The default turn pilot takes
3.06s inside the worker under other local work; a stricter 0.01%-pot run warns
at ten seconds, continues unchanged and qualifies at 25.71s. Production build
and all 37 immutable-artifact re-imports pass. Full `npm test -- --maxWorkers=1`
passes 559 tests (77 intentional opt-in skips) in 24m 51s with original
timeouts/tolerances; no saved-study failures or exclusions were introduced.

Memory uses shared exact board kernels, three f64 tables and streamed policy
hashing. The public-node allowance covers capacity growth even for narrow ranges;
oversized games fail before allocation, without silent range/action pruning.
Accepted turn pilots peak at 261,184,253 allocator-requested bytes, not total
browser RSS. Timing remains unqualified: broader pilots exceed ten seconds,
monotone has no complete-policy measurement in this milestone, and the unchanged
deep/full stress tree is explicitly refused at 2GB. These remain visible M6
failures/unmeasured cases, not dropped workloads or a full-hand release claim.

### M4. Extend to a joint flop-to-river game

- [x] Keep M2/M3's compact terminal kernels; budget/compact the complete flop
      public-policy layout before attempting full ranges. The new core already
      avoids the legacy dense private-pair equity matrices.
- [x] Start with small exact fixtures, then widen ranges and tree complexity in
      short measured pilots. Do not use narrow support as the general release.
- [x] Preserve complete future decisions, exact removal and perfect recall.
- [x] Measure total peak memory, initialization, traversal and best-response costs
      separately; investigate structural bottlenecks before adding iterations.
- [x] Validate storage compression, exact caching and symmetry changes one at a
      time against the same frozen-policy and independent-check fixtures.

Exit: broad-range complete flop studies pass the quality target. Publish any
remaining speed/memory failures rather than removing hard cases from the suite.

M4 evidence (2026-12-03): [`flop-m4-validation.json`](../../data/postflop/flop-m4-validation.json)
pins three exact native/WASM-matched, qualified complete flop games. Explicit
18-combo and 162-combo-per-seat open-tree pilots use one 50%-pot bet, one
100%-pot raise, one raise maximum and all-in on each street, at 10bb pot/10bb
stacks. Their NashConv is 0.01347bb and 0.02777bb against the unchanged 0.05bb
target. The unchanged short-facing M0 case retains all 1,176 legal flop combos
per seat and its original action grid: 0.09724bb against 0.20bb on a 40bb root
pot. These are complete configured games, not unrestricted Hold'em or replacements
for the frozen performance matrix.

Independent pairwise traversal checks every action EV, information-set response,
posterior and public history on a small weighted flop fixture, plus profile/
response parity on an open three-street game with betting after non-all-in calls.
Full-support forced checkdowns independently test the two-arrival normalization.
Shared betting geometry preserves M3 policy fingerprints; a subsequent exact
board-set cache preserves the flop fingerprint while reducing 2,402 ordered
contexts to 1,226 terminal kernels. Ordered policy histories remain separate.
The core retains f64 policies and introduces no symmetry approximation or foreign
solver code. Worker/native phase diagnostics identify training as the dominant
cost in the open flop pilots.

The broad pilot takes 40.4s to first usable WASM view and peaks at 497,935,222
allocator-requested bytes. The full-support short-facing pilot takes 7.1s with
579,216,954 allocator bytes; a separate native measurement peaks at 607,518,720
resident bytes. These distinguish native RSS from allocator requests and WASM
linear memory, not whole-browser memory qualification. Six unchanged M0 flop
cases refuse the explicit decimal 2GB solve budget; trips fits preflight but is
not trained/qualified here. Every case stays in the evidence record. M6 must
address the remaining resource failures and repeated ten-second target.

The UI exposes separate flop/turn/river grids and an explicit example that keeps
the selected accuracy. A headless-browser example qualified at 0.04031bb against
0.05bb; the ten-second warning continued correctly. Betting, both card arrivals,
showdown, undo/alternate river and retained terminal review used one frozen key.
Cancellation released the worker. Layout was checked at 375/768/1024/1440px in
both themes with reduced motion; old full-hand study and saved playback remain
separate. Regression commands and final totals are recorded with the artifact.
Validation passes 560 TypeScript tests (86 explicitly skipped), 60 core parity/
domain tests, 18 core Rust tests, 510 legacy Rust tests (62 ignored), all eight
river and three bounded turn regression pilots, typecheck and production build.
All 37 saved studies re-import successfully; repeated core builds are byte-identical.

### M5. Finish the general study workflow

- [x] Add editable ranges, pot, stacks/current wagers, board and per-seat/street
      sizes to the preserved UI; expose limitations rather than hidden defaults.
- [x] Preserve action cards, combo inspection, history, board navigation and
      completed-line review without clearing the whole workspace after a hand.
- [x] Handle edited inputs, off-tree additions, missing/corrupt data and retries
      without stale results, double-applied actions or fabricated values.
- [x] Make the new B path independent of the old 20bb manifest/depth restrictions.
- [x] Keep full-hand Practice on its old model and saved studies on their accepted
      bytes until a separately validated migration is requested.

Exit: users can configure and explore complete studies; existing useful flows
remain available and distinguishable from newly qualified results.

M5 evidence (2026-12-04): [`workflow-m5-validation.json`](../../data/postflop/workflow-m5-validation.json)
records the workflow checks. `PostflopStudy` owns session state behind a tested
interface; the UI no longer coordinates independent copies of path/solve state.
The [contract's M5 section](postflop-core-contract.md#m5-study-workflow) defines
input invalidation, explicit revised-game sizing, verified-prefix recovery,
future-card replacement, stale-message rejection and board-correct terminal
review. Minimum-bet and optional unlimited-raise controls expose the remaining
v1 factors. Display-only posterior scaling fixes broad-range combo inspection;
positive support is no longer hidden by the old 0.1% cutoff.

Actual-WASM workflow checks cover all streets and arbitrary 50/100bb roots
without a model. Headless browser checks complete flop/turn/river lines, preserve
later actions on card replacement without another solve, keep invalid suffixes
visible after edits, recover from an unavailable worker asset, and release work
on cancellation/refusal/mode changes. The usable-frame timer includes retained
line checking; an artificial 400ms delivery delay verified that it stays pending
until a usable result exists. Both themes, reduced motion and all four declared
widths pass layout/keyboard checks. General solves work with old model APIs
blocked; old full-hand study is loaded only when selected. Practice and saved
playback remain functional. Rust/WASM and all model/corpus identities are unchanged.

Final validation passes 597 regression tests (92 intentional opt-in skips),
102 portable TS checks and 18 core Rust tests, standalone typecheck and both the
full production build and final UI compile. All 37 immutable studies re-import
and the four active model components verify. M6 resource failures remain exactly
as documented by M4; M5 is not a new performance qualification.

### M6. Optimize and qualify the fixed workload

- [x] Profile expensive operations and remove redundant computation first.
- [x] Run matched short pilots for layout, cache, SIMD and parallel changes.
- [x] Compare any external engine under identical inputs, quality definitions,
      compiler settings and hardware before claiming a clear improvement.
      Not invoked: no external engine or comparative speed claim was adopted.
- [x] Prefer our own mathematics; adopt dependencies/code only with a demonstrated
      benefit and an explicit compatible licensing decision. Do not silently
      change the project's MIT licensing because a reference is AGPL.
- [x] Run repeated Mac/browser timing qualification only after cheap correctness
      and performance pilots justify its cost. Include all frozen suite cases.
- [x] Report quality, per-case latency distribution, memory and coverage together.

Exit: demonstrate the agreed per-configuration timing goal, or document concrete
misses and their causes. A quality failure is never converted into a speed pass.

**M6 assessment, 2026-12-05:** [measured evidence](../../data/postflop/performance-m6-validation.json)
and [reproduction](../../postflop-core/README.md#m6-performance-evidence).
Native profiling identified allocator churn and repeated exact terminal work.
Reusable depth scratch, tied-rank marginal reuse, exact-zero shortcuts and one
redundant normalization removal preserve the f64 policy fingerprints. Profile
and best-response recurrences now share leaf calculations, retaining separate
expectation/maximization and the independent response checks. Exact frozen-path
view reuse is bounded; no ranges, action grids or requested targets change.

Matched short WASM training is 12–28% faster across the three probes;
qualification is roughly one-third faster. These are fixed-work measurements,
not claims of stronger strategies. A preliminary single-case SIMD probe was
inconclusive and was not adopted. Two native processes improved independent-job
throughput, not single-solve latency; browser threading was not introduced.

All 24 unchanged configurations remain visible: 16 pass requested NashConv;
8 are refused by the exact-layout conservative 2GB projection. Thirteen frozen
cases complete all 30 fresh-worker trials below ten seconds (p90 0.008–6.178s).
Flop-trips, turn-two-tone and turn-paired remain slow at approximately 13.2s,
23.2s and 27.4s in the final pilot. The separate 18-combo `narrow-open` pilot
misses the repeated goal at p90 10.295s (12/30 within ten seconds); it is not the
broader UI flop example. Known slow/refused cases are not repeated merely to
inflate sample counts. The full-workload speed/memory goal **does not pass**.

Worker timing includes startup through delivery but excludes form/React rendering;
it is not full-app qualification. The actual default river UI separately passes
30 keyboard-driven form-to-usable-frame trials at p90 50ms. Cold-browser and
production-build timing are not qualified. Confidence intervals and these scope
limits stay in the evidence; 30 successes are not population-percentile proof.
Sampled task-owned Chrome RSS peaks at 1.415GB, distinct from allocator/WASM
high-water and not a guaranteed physical-memory bound. Headless checks cover
all declared widths/themes, reduced motion, terminal review, card replacement,
overrun continuation, real cancellation and preserved legacy/accepted paths.

The remaining causes are concrete: private-combo × ordered-public-history ×
action f64 tables refuse large games before allocation, and repeated full-tree
training still dominates slower fitting cases. Cache/allocator fixes do not remove
those products. Further work needs measured exact-layout/algorithm improvements,
not unreported grid/range reductions or more blind iterations. M6 exits under its
documented-misses criterion; it is not universal ten-second or full-hand GTO release.

Final checks pass: 601 regression tests (99 intentional opt-in skips), 107
portable checks, 20 core Rust and 510 legacy Rust tests (62 legacy ignored),
standalone typecheck, production build and resolver build-trace verification.
All 37 saved studies and four pinned model components verify unchanged.
Regenerating the WASM and build manifest produces byte-identical artifacts.

### M6 follow-up: exact working layout and chance-branch execution

The [2026-12-07 receipt](../../data/postflop/performance-followup-2026-12-07.json)
records the unchanged workload and policy identities. The implementation now
retains regrets/averages only, normalizes exact f64 rows into bounded scratch,
and hashes identical frozen bytes in blocks. Its solving preflight counts the
actual retained-row/node layout and per-lane scratch rather than inflating M1's
different proposed representation. Incomplete/over-budget games still refuse
before policy allocation; no action, private combo or future card is removed.

Optional shared-memory execution splits disjoint public chance subtrees and
reduces their outputs in original card order. The browser selects bounded four/
eight-lane plans only when capabilities, work size and the unchanged budget allow
it; small/river games remain serial. Cancellation destroys the nested workers.
Build provenance includes the pinned threaded toolchain and retained open-source
license notices. DCFR parameters, target and full information-set response
definition remain unchanged. A tested averaging-parameter change was rejected
because it worsened a qualifying case; more iterations are not counted as an
execution optimization.

Same-host foreground pilots retained all three original frozen keys/NashConv
values. Flop-trips, turn-two-tone and turn-paired changed from approximately
15.2/25.8/30.0s to 6.7/11.8/12.9s (54–57% lower totals). Visibility was tracked
throughout and competing test CPU quiesced. These are one fresh worker per case,
not p90 qualification. The old binding used an equivalent QA adapter while the
candidate used the real app worker; asset startup/transport are not an identical
cold-load comparison. Earlier uncontrolled/background diagnostics are retained
as such; the measurement helper now prevents hidden/unknown-visibility trials
from qualifying the repeated foreground timing goal.

Eighteen unchanged cases now fit the 2GB working projection (previously sixteen).
Seventeen qualify within the 60s whole-workload diagnostic cap. Newly fitting
flop-connected qualifies at 32 updates, using 1.404GB WASM memory in 35.5s;
turn-monotone fits but remains unfinished at that measurement cap. Six large
trees still refuse explicitly. Sampled whole-Chrome RSS totals 2.16GB; this is
not a guaranteed physical-memory peak. Remaining slow cases, repeated foreground
timing and large-tree memory are still blockers to universal qualification.

### Interactive speed/quality follow-up, 2026-12-08

With the user's approval for modest strategy-error trade-offs, new interactive
studies default to **Quick study, 2% starting-pot NashConv**. Balanced (1%) and
the original Standard (0.5%), plus tighter settings, remain explicit choices.
The core/audit default and frozen benchmark acceptance target are unchanged.
Overruns never silently relax the selected tolerance. All cards, exact ranges,
actions, f64 arithmetic and both full information-set responses are retained.

The [measured receipt](../../data/postflop/interactive-speed-2026-12-08.json)
separates this looser target from the original protocol. Earlier qualification
checkpoints avoid overshooting fast convergence; large layouts spend 12 updates
training before their first expensive check. Same-host exploratory totals changed
from 25.34/5.80/10.15/11.19s to median 7.89/2.22/5.24/5.85s for flop-connected,
flop-trips, turn-two-tone and turn-paired respectively. These compare one baseline
trial with three quick trials, not a randomized p90 qualification experiment.
Attained quick NashConv is 1.60–1.80% of pot, not the original <=0.5% gate.

One foreground pass over all 24 unchanged input configurations at the explicit
2% target qualified 17, all within ten seconds. Six oversized layouts still
refuse; turn-monotone remains unqualified at a 30s measurement cap (last check:
3.650% at 128 updates). Those seven cases stay in the denominator. The app itself
continues on overrun; the cap belongs only to the benchmark. The full-workload
timing/memory goal remains **not passed**. No Practice policy or accepted saved
study was retrained, relabeled, or replaced by this interactive setting.

Verification: portable release tests pass in serial (25) and parallel (26)
configurations; native/WASM and independent response/view checks pass (140).
Vitest passes 454 tests with the unchanged exhaustive saved-flop oracle file
excluded; it is not reported as a full-suite rerun. The production build verifies
all saved artifacts and pinned model components. Headless desktop/mobile QA
checks Quick/Standard selection, requested/attained quality, Practice's actual
22 disagreement, light/dark layouts, reduced motion, keyboard focus, overflow
and console errors. No CI was dispatched.

### Exact blocker/root-view follow-up, 2026-12-08

The [speed and reconstruction receipt](../../data/postflop/exact-speed-reconstruction-2026-12-08.json)
records unchanged-game execution work and rejected pilots. A native profile
identified terminal blocker/strength kernels as the main active CPU work, not
the final global discount sweep. Lazy integer support counts now prove genuinely
zero compatible mass without repeatedly scanning every opposing hand. Tiny
positive mass still uses the original cancellation-protected ordered sum; tests
include 1e-300 and signed zeros. Shared two-card masks simplify the direct scan's
collision predicate. No epsilon pruning, hand bucketing or precision reduction
was introduced.

Qualification also retains its already-computed root **profile** action values.
The initial view no longer traverses the game again for those values. Reuse is
root/current-snapshot only, invalidated by training, and never substitutes BR
values for action EVs. Paired native root-view work dropped from approximately
58–595ms to 0.02–0.13ms, with identical policy identities, quality and views.
Whole-solve timings were mixed, including a slower monotone-turn native median;
the report does not claim a universal CPU improvement. Active-index copies,
dynamic public-card scheduling and a CFR+ linear-average pilot were rejected.
Four lanes were slower than eight in the matched fitting-turn probe.

A new foreground browser pass at the same explicit 2% target qualified 18/24
inputs; 17/24 finished within ten seconds. The monotone turn qualified after 192
updates in 37.81s, with NashConv 0.180334bb against 0.200000bb. Its latency still
fails. All six memory refusals remain visible. Three repeats on four fitting
inputs and one full pass are exploratory evidence, not p90 qualification. A
35-sample, retained largest-fitting session measured 1.402GB allocator high-water
and 1.874GB browser-process-tree RSS high-water. RSS includes shared-page double
counting and can miss between-sample peaks; this does not supersede earlier
over-goal measurements or establish a total-browser bound for all inputs.

Verification: Rust release serial (30) and parallel (31), native/WASM/independent
audits (140), the selected Vitest suite (454), type-checking, artifact integrity,
production resolver tracing and headless development/production worker checks
pass. The unchanged exhaustive `lib/solved-flop.test.ts` was excluded, not counted
as a full-suite rerun. Production compilation initially encountered a stale
Webpack chunk-cache reference; moving only that recoverable production cache
aside allowed a clean compile without a code/config workaround. Existing circular
chunk warnings remain. Desktop/mobile, light/dark, reduced-motion, keyboard
actions, terminal review and overflow checks passed. No CI was dispatched.

### Browser-local bounded-memory investigation, 2026-12-08

The user chose a new bounded-memory exact-game algorithm rather than a native
backend, paid compute or undisclosed tree reduction. This is an investigation,
**not an implemented solver or a new memory/latency qualification**.

After removing later-card-blocked rows, the six refused games would still need
4.20GB, 24.70GB, 15.85GB, 129.61GB, 2.29TB and 6.42GB for two f64 tables alone
(respectively flop-rainbow, flop-two-tone, flop-paired, flop-monotone,
flop-stress-deep-full and turn-stress-deep-full). Those numbers are a lower bound
for that tabular representation, **not for every exact-game algorithm**. Merely
compacting blocked rows cannot put any of them under 2GB. Lossless compression
has no demonstrated ratio sufficient for the largest inputs.

The researched candidate is [CFR-D with safe subgame reconstruction](https://poker.cs.ualberta.ca/publications/aaai2014-cfrd.pdf).
It retains trunk regrets/averages and subgame-root counterfactual values while
discarding child policies. The memory saving costs additional solves and
runtime reconstruction; a ten-second result does not follow from the paper.
Its children need counterfactual, not merely ordinary, best-response consistency,
including information sets with zero own reach. Approximate child solves and
reconstruction introduce errors that must be accounted for. Naively solving each
street with fixed posterior ranges is not this algorithm.

The user accepted longer initial/uncached waits **for a reconstruction pilot**;
this does not accept an unmeasured production architecture. Implementation sequence:

1. Define a private subgame interface retaining the original exact private
   support, separate realization/counterfactual reaches, public history and the
   original-root payoff basis. `GameSpec.validate()` currently drops zero-weight
   rows; it cannot serve as this interface unchanged. Keep root-input validation
   intact rather than weakening it globally.
2. Prototype one safe public-history cut on a tiny independently enumerable
   game. Test zero-own-reach deviations, correlated card removal and non-unique
   child equilibria; compare the reconstructed **whole-game** policy's profile
   and both responses. An isolated child NashConv is insufficient.
3. Produce an allocation ledger for trunk + all retained frontier summaries +
   one live child + ancestor frames + kernels + evaluation and browser overhead.
   A street cut alone may leave an oversized turn child; investigate recursive
   public-action/chance cuts, never individual hidden-hand cuts. Reject an
   incomplete ledger rather than replacing the current preflight with a hopeful
   estimate. Prototype estimates are not permission to allocate or serve.
4. Freeze trunk, safety summaries and deterministic reconstruction/error-budget
   recipe together. A cache miss must not silently change the displayed strategy
   or report a newly resolved child as the old full policy. Bound both caches and
   reconstruction memory. Measure initial solving and uncached/cached navigation
   separately, including exact whole-policy qualification cost.
5. Only after independent correctness and real allocation evidence, run matched
   cheap pilots against the existing exact solver. Preserve cards, ranges,
   actions and selected target; stop before long runs if repeated child solves
   make the latency objective less achievable. Do not expose it as a user model
   until these gates pass. Practice and accepted artifacts stay on their current
   paths.

The first test-only pilots live in `postflop-core/tests/reconstruction.rs`.
Their independent normal-form enumeration is capped at 4,096 payoff cells; it
is an audit oracle, not a scalable replacement solver. They test a non-unique
local solution that permits an upstream deviation, full/private information-set
consistency, exact blocker-conditioned Hold'em payoffs, zero-own-reach summaries
and whole-game response evaluation after one-sided reconstruction. This does
not yet implement CFR-D training, recursive allocation bounds or browser serving.

The additional [depth-limited solving paper](https://arxiv.org/abs/1805.08195)
supplied by the user motivates a second cheap correctness comparison: single
leaf values versus incomplete/complete response menus. Acceptance must use the
original whole game's responses, not the reduced menu's own score. No neural
training, approximate public leaves, universal 2GB claim or replacement of
instant precomputed navigation is accepted by these tiny tests.

Reproduce the small oracle results with
`POSTFLOP_RECONSTRUCTION_REPORT=1 cargo test --release --manifest-path postflop-core/Cargo.toml --test reconstruction -- --nocapture`.
The incomplete-menu toy had nearly zero restricted-game NashConv but about 2
units of full-game security loss; the complete menu achieved 0.00003634 NashConv.
Safe reconstruction passed four different Hold'em river payoff structures,
including blocker correlation and zero-own-reach summaries, without worsening
the exact whole-conditional-game bound. These are small correctness findings,
not a trained blueprint, generalized value oracle or deployed memory solution.

### Matched continuation selection, 2026-12-08

The [matched comparison](../../data/postflop/continuation-comparison-2026-12-08.json)
uses one shared exact payoff/response evaluator and the same safety summaries,
DCFR parameters, requested thresholds and frozen source for both adapters.
It includes the preceding four exact two-holding river spots, four fresh weighted
8/16-holding configurations, and two public-chance families with 8/32 holdings
per seat. Ten fresh native processes per adapter/configuration run serially in
balanced ABBA order. The compact-layout follow-up adds 60 runs; 260 total.

Both adapters qualify every measured game. Structured reconstruction wins six
of the ten configurations, including three fresh wider-range cases and both
48-river families. The complete local continuation menu saves only hundreds of
optimizer bytes in the materialized comparison and often needs more updates;
it remains useful as a comparator, not discarded as universally inferior.
This menu is **complete for the declared check/all-in river game**, not an
approximate four-policy flop leaf model. The public turn trunk is forced
check/check; all river arrivals and configured river actions remain explicit.
Neither restrictions nor these pilot fixtures replace the original 24 cases.

The selected follow-up is one-sided safe reconstruction from a pinned summary
recipe. It discards the replaced IP betting rows and every per-river pair table,
retains untouched policy rows/CFV safeguards, and materializes one exact child
at a time. Shared native rank evaluation now occurs once per holding/board;
payoff caching uses the pure settlement seam for loss/tie/win rather than
repeating evaluator/settlement work per private pair. Independent pairwise tests
confirm exact payout bits, blocker handling, whole-game BRs and zero-own-reach
safeguards. Dense/compact reconstruction produces identical frozen strategies.

On the 32-holding/seat family, compact reconstruction uses **126,773 controlled
peak bytes versus 1,310,069** (90.3% lower), at 24.89ms versus 24.05ms optimizer
time (3.5% higher). Whole native process RSS peaks change from 5.54MB to 3.21MB;
this is not browser memory. The same compact layout's multi-valued solve takes
35.18ms. Original-game NashConv is 0.001135bb / 0.001068bb respectively, both
below the identical 0.020000bb target. Source preparation and process startup
are recorded separately; these times are **regeneration, not from-scratch solving**.
Compact layout is not always better: the single-river follow-up increases both
controlled memory and time, and the small eight-holding family's RSS increases
slightly despite lower controlled allocation. Keep those costs visible.

Eight new integration checks and a shared example check pass alongside existing
release tests (39 serial / 40 parallel all-target passes). The unchanged portable
artifact checks pass. There are no public/WASM/Practice/saved-policy changes;
no browser QA, full app build, full npm suite or CI dispatch is claimed for this
native-only milestone. Reproduction commands live in the
[crate README](../../postflop-core/README.md#native-continuation-comparison).

Next required work is source-free CFR-D trunk training, strategic turn/flop cuts
with the original-root payoff/reach contract, a version-pinned reconstruction
serving interface, and whole-game/native/browser qualification. A compact source
recipe does not bootstrap an oversized game whose full source cannot yet fit.
The original six memory refusals and slow monotone turn remain unresolved.

### Source-free strategic decomposition, 2026-12-08

The [native CFR-D receipt](../../data/postflop/source-free-cfrd-2026-12-08.json)
records a source-free bootstrap, not regeneration from a pre-solved full policy.
The adapter starts empty trunk regrets, trains disposable river children with
the original exact support/reaches/payoff basis, and discards their policies.
The original game rules/evaluator are reused; an independent private-pair
profile/BR recurrence matches frozen production turn/flop policies. No posterior
revalidation drops zero-own-reach hands. This remains native-only research.

Two concrete corrections were necessary. Alternating child updates resolved
unfinished child solves. Approximate profile CFVs were insufficient as safety
constraints; stored safeguards now average conservative CBR envelopes, while
trunk regret training still uses profile values. Trunk realization averages and
safety summaries receive identical discounts. Ordinary uniform CFR-D is retained
as a control; this weighted variant is assessed by its actual frozen whole-game
NashConv, not claimed as a new general convergence proof. The child tolerance
is a per-private-hand root counterfactual response gap, not a pointwise bound
on every descendant information set.

The default cut precedes river chance. Training still visits every river, but
stores three boundaries rather than 144 in the turn fixture, and 245 rather
than 11,760 in the flop fixture. Recovery's Take/Follow information set precedes
the same public card. A regression checks that moving the cut preserves every
trained trunk-policy bit. Bounded stack scratch reduces allocation churn without
removing any represented hand. Both seats are recovered independently from a
JSON-round-tripped, hash-pinned trunk/CFV recipe; changed recovery settings,
missing records and attempts to resume frozen training fail closed.

These are five explicit **two-holding/seat, 2bb-pot/2bb-stack** games, with a
1bb bet plus all-in and no raises on each street, not the original 24 cases.
All future public arrivals and configured strategic actions remain represented.
At 1,024 trunk updates all three turn roots pass the unchanged 0.010bb target:
NashConv 0.006288/0.007480/0.003829bb, in 21.39/24.26/23.70 native seconds.
Their peak controlled allocation is about 0.863MB, native RSS 3.87–3.90MB.
These are measured native costs, not browser timing/memory qualification.

At 256 updates the dry and paired flops **fail** the same target: 0.010522 and
0.015586bb, taking 172.01 and 219.66 seconds. Child root-error, recovery gadget
and safety-excess checks all pass. Peak controlled allocation is about 2.15MB
versus 17.38MB for dense solving; native RSS is about 5.2MB versus 20.3MB.
The dense solver qualifies those same games in 0.28/0.47s. It also beats CFR-D
on memory for these tiny turn games. Do not turn a memory result or a near miss
into a quality/speed pass. Larger flop iteration runs were stopped at this
pilot stage: repeated child solving, not missing source data, is the CPU blocker.

Keep the current public backend. Next useful work is a cheaper exact-game child
solve (for example a small sequence-form pilot with zero-own-reach correction),
not another blind outer-iteration campaign. Generalization also requires the
production compact terminal kernels instead of this capped private-pair oracle,
recursive cuts where one child remains too large, a complete allocation ledger,
and native/browser serving qualification. No website, WASM, accepted artifact,
Practice model, quality threshold, neural training or paid compute was changed.

### Cheaper child solves, 2026-12-10

The [matched receipt](../../data/postflop/cheaper-children-2026-12-10.json) compares
the same three turn and two flop inputs, exact support, every declared action/
arrival, trunk algorithm/budget, 0.010bb whole-game target, 0.002bb child root
response target and 0.0002bb recovery/safety targets. Recovery retains its
2,048-update cap and algorithm. Only the training-child adapter changes.

A bounded hand-written sequence-form LP obtains both players' realization plans
from one primal/dual solve. Original inequalities, flow, duality and actual
counterfactual responses are checked; off-own-reach play receives a CBR repair.
Budget or numerical/response failures discard all candidate rows and use the
unchanged complete DCFR child. No actions, positive ranges or boards are pruned.
The new adapter pins a distinct recipe identity; the old default and a known
legacy DCFR recipe key remain unchanged. No dependencies or licenses changed.

Profiling the matched turn runs puts most old training CPU in repeated child
iterations, not construction/recovery. At 512 updates LP is faster but not
uniformly better: the dry turn misses NashConv and one safety check, while its
DCFR control passes. Those failures remain recorded. At 1,024 matched updates
**both adapters pass every gate on all three turns**. LP uses 2.84/3.27/3.05s
versus 20.63/23.58/22.32s, with NashConv 0.006434/0.006225/0.003528bb. These are
native pilots, not repeated browser p90 qualification or unrestricted GTO.

The 128-update dry/paired flops take 26.17/29.64s with LP versus 98.15/115.92s
with DCFR. **Both adapters still fail NashConv**: LP 0.028031/0.034916bb versus
DCFR 0.023384/0.029916bb; child/recovery/safety checks pass. Controlled peaks stay
about 0.86MB for turns and 2.15MB for flops. Native RSS is around 4–6MB, with
small per-run increases/decreases; no general memory-reduction claim is made.
Rare LP rejections use the verified fallback and are included in all timings.

Keep the new adapter opt-in for native research and preserve the existing public
backend. Child accuracy alone does not establish faster trunk convergence;
compare whole-game quality at each compute budget. Larger ranges/trees still
need compact production kernels, an enforced allocation ledger, recursive cuts
and browser/native serving qualification. The original six memory refusals and
slow monotone turn, Practice and all accepted serving artifacts are unchanged.

### Equal-wall flop comparison, 2026-12-11

The [equal-allowance receipt](../../data/postflop/equal-wall-2026-12-11.json)
reinvests the cheaper child solves in more complete flop trunk updates. Each
pair starts from empty regrets on the same exact two-holding/seat game. Total
allowances include preparation, training, freeze/JSON round-trip, reconstruction
and full original-game qualification. Both methods share a validation reserve;
actual elapsed time and unused headroom are reported, not padded. The controller
uses the longest observed update plus 10% for admission, not a hard preemption
guarantee. No intermediate whole-game checks or best-checkpoint selection occur.
Timing is outside recipe identity; single-update/batch policy parity is tested.
Zero completed updates produce no strategy/score, never a uniform fallback.

At 30 seconds, LP reaches 110–113 updates versus DCFR's 27–32. All four processes
fit and all child/recovery/safety checks pass, but **all fail whole-game NashConv**.
The credible improvement justified a 90-second extension, not a gate change:

| Spot / common reserve | Children | Updates | NashConv (bb) | Full process (s) | All gates within 90s |
| --- | --- | ---: | ---: | ---: | --- |
| Dry / 8s | DCFR | 99 | 0.037780 | 84.22 | No: NashConv |
| Dry / 8s | Sequence-form | 375 | 0.009255 | 86.57 | **Yes** |
| Paired / 12s repeat | DCFR | 69 | 0.098277 | 80.21 | No: NashConv |
| Paired / 12s repeat | Sequence-form | 352 | 0.011367 | 84.16 | No: NashConv |

The original paired LP run with an 8s reserve reached 330 updates and
0.011667bb, but validation took 8.43s and the full process exceeded 90s by
0.27s. That result remains a quality **and** timing failure. Both adapters were
repeated with the same larger 12s reserve, in reversed order; the repeat is not
a replacement for the original miss. Different completed counts reflect actual
machine throughput, not altered stopping gates. No failure is promoted because
it is close to 0.010bb.

Whole-game target remains 0.5%-pot (0.010bb here), child error 0.002bb,
recovery/gadget/CFV-excess 0.0002bb, and both child/recovery caps 2,048. All
declared cards/actions/range support and f64 math remain intact. Controlled
peaks stay about 2.15MB; whole native RSS is about 5.8–6.3MB. Controlled tracking
resets after fixed fixture decoding; native RSS includes it. Neither measures
whole-browser RAM. These single serial pilot pairs are not repeated p90 timing,
unrestricted Hold'em, fresh-board generalization or full-hand exploitability.

Prefer the checked sequence-form child adapter for further **native** work:
it buys materially better flop quality under the same allowance, but the paired
flop still fails and recovery time varies. Keep it opt-in. Larger-range compact
kernels, recursive allocation bounds and original-workload/browser serving
qualification remain required. No public solver, Practice, saved corpus,
generated WASM or accepted artifact changes. Release tests pass: 55 serial,
56 parallel, plus two generated-artifact checks. No CI run was dispatched.

### Paired-flop qualification and fresh boards, 2026-12-12

The [fixed-budget receipt](../../data/postflop/sequence-flop-validation-2026-12-12.json)
extends only trunk training, keeping sequence-form children, the original game,
every exact arrival/action, 0.010bb NashConv, 0.002bb child and 0.0002bb recovery
gates, and both 2,048-update child/recovery caps. No child algorithm, averaging,
regret math, payoff/range abstraction or safety tolerance was changed.

The paired flop passes all quality/safety gates at **512 trunk updates**:
0.007414bb NashConv in 96.72s. A second independent from-scratch run after adding
the fresh fixtures produces the identical recipe key and NashConv in 100.09s.
The previous 352-update 0.011367bb miss remains historical evidence. More trunk
training was sufficient for this spot; this is not proof that approximate-child
error can never limit convergence. Neither new run meets the earlier 90-second
allowance, and no ten-second browser/whole-workload claim follows.

Before fresh results, freeze 512 updates and preselect three board-only changes.
Holdings, weights, pot, stacks, sizing tree and all quality/cap parameters stay
fixed. Each native process starts with empty regrets and receives no source
policy. Exact dense controls are separate processes, not continuation inputs.

| Board | NashConv (bb) | Full process (s) | Native peak RSS (MB) | Quality/safety |
| --- | ---: | ---: | ---: | --- |
| Ac Jd 7h | 0.008667 | 108.86 | 5.88 | Fail: recovery |
| 6c 7d 8h | 0.000458 | 81.03 | 5.41 | Pass |
| 2h 6h Th | 0.008194 | 107.50 | 5.42 | Pass |

All three fresh flops pass the original-game NashConv target. The high-card
failure is **not** an inaccurate LP child: 6,021,120 training children pass,
with zero fallback and worst root response error 2.7e-15bb. Final reconstruction
has four gadget cap hits (worst error 0.000322bb) and 58 CFV-excess hits (worst
0.000234bb), above the unchanged 0.0002bb gates. This is a retained rejection,
not an accepted candidate because its aggregate NashConv passes. The next
isolated bottleneck is recovery within its existing constraints, not simply
more training-child iterations or a relaxed safety gate. No further tuning on
the fresh batch is presented as held-out validation.

Controlled peaks remain about 2.15MB; whole native RSS is about 5.4–6.0MB. Fixed
mode's full-process timer includes fixture preparation/startup/output that its
native phase timer excludes. Allocator peak resets after fixture decoding; RSS
includes it. Dense controls are faster on these tiny fitting games, not routed
into the source-free solver. This is not a general time/memory improvement over
the production dense backend or evidence that the original oversized trees fit.

Tests validate exact support and board-only changes, and independent pairwise
whole-game response values on all fresh boards. The runner now reports a
combined quality/safety/conservation verdict and actual measurement date instead
of a stale fixed date. Preserve the public solver, Practice, saved corpus,
generated WASM and accepted models unchanged; keep this research path opt-in.
Release checks pass: 56 serial and 57 parallel all-target Rust tests plus two
generated-artifact identity checks. No app build, browser QA or CI dispatch was
needed for this native-only fixture/measurement change.

### M7. Consolidate documentation and retire obsolete paths

- [x] Classify documentation as current guidance, accepted-result provenance,
      active protocol input, superseded narrative or unrelated work.
- [x] Maintain a concise README/setup guide, domain/architecture reference, this
      current plan, and a compact accepted-results ledger/runbook.
- [x] Extract useful findings, exact definitions, acceptance evidence, hashes,
      reproduction commands and current limitations before deleting old reports.
- [x] Remove superseded experiment diaries/plans from the working tree; use Git
      history rather than a new giant archive or concatenated document.
- [x] Keep machine-consumed protocol JSON, hash chains, fixtures and active model
      dependencies unless their callers are deliberately retired and verified.
- [x] Remove unused implementation paths only after caller/usage checks and
      regression tests. Experimental does not mean unused: old Practice remains.
- [x] Check links and reproduction references after consolidation.

Exit: one discoverable current direction, retained provenance and no broken
runtime/test dependencies. Documentation is consolidated in [the map](../README.md),
[current architecture](architecture.md), [accepted ledger](accepted-solutions.md)
and [research findings](research-findings.md). The user approved the documentation
cleanup for commit/push on 2026-11-29 and implementation retirement on 2026-12-06.

M7 retires only the uncalled one-street hook/worker, old action-tree workspace/
navigator and range-editor wrapper, standalone Rust crate, generated WASM copies
and diagnostics toggle/exclusive styling.
Static caller checks confirmed that neither live mode, Practice, saved studies
nor reproduction scripts used that engine. Shared strategy-display types and bb
formatting were extracted into pure modules rather than retaining a dead worker
API. Live workspace assertions replace obsolete UI tests; an architecture test
guards retired references and the display boundary. No active Rust mathematics,
portable generated identities, model components, machine-readable evidence or
saved-study bytes are changed. Git recovery and the exact retained boundaries
are documented in architecture; no second experiment archive was created.

M7 verification: `npm test -- --maxWorkers=1` passes 597 tests with 99 intentional
opt-in skips (23 minutes). `npm run test:postflop-core` passes 20 Rust tests and
107 native/WASM checks (29 opt-in skips); `npm run typecheck`, `npm run build`
and `npm run practice:verify-resolver-build` pass. The build re-verifies all 37
saved studies and four pinned model components. Portable WASM/manifest hashes
remain byte-identical to M6. All 25 retained Markdown files have valid relative
file links. Isolated headless Chrome verifies qualification, showdown/rewind,
combo retention, existing full-hand study, Practice, saved feedback and cleaned
Settings; checked widths 375/768/1024/1440, light/dark and reduced motion, with
no observed overflow or captured console errors. This is regression QA, not a
new full-workload latency or full-hand strategy certificate. No CI was dispatched.

## 5. Verification matrix

### Mathematical and rules coverage

- Exact cards, evaluator outcomes, blockers, compatible joint deals, weighted and
  suit-specific ranges; empty/invalid/incompatible distributions.
- Both seats; fresh streets and facing bets; every modeled size; minimum raises,
  short all-in reopening rules, repeated raises, clipped/duplicate targets,
  unmatched wagers, folds, ties, all-ins and every remaining street transition.
- Rainbow, two-tone, monotone, connected, paired and trips boards; turn/river
  arrivals and no access to hidden cards or future board information.
- Deterministic regret/averaging tests, small-game convergence, trajectory recall,
  profile values and information-set best responses that integrate hidden hands
  before maximizing. Never allow a responder to know the opponent's private hand.
- Probability normalization, payoff conservation and independent action-EV checks
  of the frozen representation. Preserve established numerical checks on accepted
  fixtures; document scale-aware tolerances rather than relaxing them after failure.
- Exhaustive action/chance traversal for bounded reference games, including
  off-policy actions and unavailable EVs at zero compatible opponent reach.
- Target complete reachable branch coverage of critical rules/session/codec
  modules, report uncovered branches and justify unreachable ones. Supplement
  with property/generated tests for larger spaces. Neither code coverage nor a
  finite fixture suite proves every possible user configuration correct.

### Performance workload and methodology

- Prespecify cases across flop/turn/river, stack/pot/SPR variation, narrow-to-full
  ranges, asymmetric/suit-specific weights, board textures and betting grids,
  including more than one raise where the configured tree permits it.
- Cover pairwise interactions and deliberate hard cases; do not promise an
  exhaustive Cartesian product over arbitrary continuous user inputs.
- Use cheap short repeats during pilots. For final timing qualification, use at
  least 30 fresh-result runs per case and report sample count, p50, empirical p90,
  maximum, failures and the fraction <=10 seconds. Report sampling uncertainty;
  a small empirical sample is not proof of a population percentile.
- Run latency trials serially without competing benchmark workers. Record Mac,
  browser, power/thermal context, thread count, build and cache state; keep the
  corpus and target quality fixed. Run independent throughput tests separately.
- Include full-range and memory-stress cases in reports even if they overrun or
  are refused under a selected budget. Report any declared support envelope.
- Measure navigation separately and ensure branch changes do not trigger hidden
  expensive recomputation when a pinned continuation already exists.

### Transport, UI and regressions

- Native/WASM card, action, game-key and result parity; immutable snapshot
  identities; malformed messages; stale jobs; worker errors; true cancellation;
  warnings followed by successful completion; resource cleanup and retries.
- Progress and controls remain responsive while computing. Input edits cannot
  display an old result as a solution for the new game.
- Headless Chrome only: isolated temporary profile, `--headless=new --mute-audio`,
  loopback-only CDP, no personal browser tabs; close task-owned instances after QA.
- Exercise desktop/mobile widths 375/768/1024/1440, light/dark, reduced motion,
  keyboard focus, accessible statuses, complete action flows and console/network
  inspection. Mobile UI parity is distinct from the Mac timing qualification.
- Regression-check accepted solved artifacts, full-hand Practice, drills and
  relevant history/stats behavior without changing old model identities.
- Use targeted tests while iterating, then appropriate Rust release tests,
  `npm test`, `npm run typecheck`, and `npm run build` for affected milestones.
  Regenerate committed WASM outputs with source changes; never edit them by hand.
- Keep full CI PR/manual-only. Do not trigger full CI merely to commit a milestone.

## 6. Guardrails and later work

- Keep milestones small and reviewable; commit/push major verified improvements
  when authorized. Preserve unrelated dirty worktrees and user edits.
- No paid compute, hosted database, dependency/license migration or cloud service
  is a prerequisite for B. Obtain new authority if one becomes necessary.
- No new neural fitting/distillation, broad corpus expansion or historical
  experiment reruns merely because those tools already exist.
- If credible pilots cannot meet quality plus resource goals, report the measured
  bottleneck and compare substantive algorithm/layout alternatives. Do not conceal
  it with more iterations, smaller undisclosed ranges or an old-policy fallback.
- Later rake work must validate actual payoffs, returned bets, cap/rounding rules
  and the correct response metric before exposing a qualified raked solve.
- Later C work must establish preflop and full-game policy quality plus any
  re-solving safety requirements. B's conditional-game NashConv does not certify
  a composed full-hand opponent or promise it will be fast automatically.

## 7. Evidence and references

Current code seams to inspect again before implementation:

- [Live study controller](../../components/solver/useSolverStudy.ts) and
  [public study replay](../../lib/solver/study-engine.ts).
- [Hand rules](../../lib/practice-engine.ts),
  [modeled actions](../../lib/neural-policy.ts), and
  [pinned full-hand manifest](../../data/practice/full-hand-manifests.json).
- [Native public-belief solving](../../preflop-solver/src/blueprint/public_belief.rs)
  and [saved-game wrapper](../../preflop-solver/src/blueprint/public_belief/solved_spot.rs).
- [Exact-flop allocation](../../preflop-solver/src/blueprint/public_belief/solved_spot/exact_flop/tree.rs)
  and [independent response check](../../preflop-solver/src/blueprint/public_belief/solved_spot/exact_flop/check.rs).
- [Accepted library contract](solved-spot-library.md),
  [shard format](flop-shards.md), and
  [matched live turn benchmark](matched-turn-2026-11-17.md).

The current narrow exact-flop implementation retains a dense f64 private-pair
equity table for each of 2,402 ordered board contexts. At 1,176 starting combos
per seat, that layout alone projects to 26,575,266,816 bytes (about 24.75GiB),
before betting arrays. This is allocation arithmetic, not a measured full-range
run, and is why merely lifting its 32-combo/512MiB accumulator guards is not a plan.

Primary external references, not imported code or evidence of our performance:

- [CFR](https://papers.nips.cc/paper_files/paper/2007/hash/08d98638c6fcd194a4b1e6992063e944-Abstract.html)
  and [DCFR](https://arxiv.org/abs/1809.04040).
- [OpenSpiel response/NashConv definitions](https://github.com/google-deepmind/open_spiel/blob/master/open_spiel/python/algorithms/exploitability.py).
- [Rust postflop reference](https://github.com/b-inary/postflop-solver) and
  [its browser implementation](https://github.com/b-inary/wasm-postflop), both with
  licensing constraints to review before adoption; their results are not ours.

Resume instruction: M0–M7 implementation/assessment are complete. The full timing
workload is not qualified; consult M6's explicit misses before further speed work.
No new training is authorized by completion of this roadmap.
Preserve the exact joint game, measured resource refusals and current runtime/
artifact identities; do not interpret M4 pilots as passing the full timing matrix.
