# Portable postflop contract (v1)

M0 frozen specification, 2026-11-30. Implementation status belongs in the
[plan](general-postflop-implementation-plan.md). This contract does not activate
a new policy or claim a solve time. The existing callers remain mapped in
[current architecture](architecture.md).

## Game identity and amounts

`schemaVersion: 1`; seats are **0=OOP, 1=IP**, unlike the old model's BTN-first
indexing. An adapter must map OOP to BB and IP to BTN explicitly.
Cards and triangular combo keys retain `lib/cards.ts` representation.

All chip fields are nonnegative JSON-safe integers, with explicit `unitsPerBb`.
The minimum opening bet is `betting.minBet`; bb is a display/quality unit, not
an implicit rounding step. Money totals must fit JavaScript's safe-integer range.

- `potBeforeStreet` excludes both current `streetBets`.
- `stacks` are chips behind, excluding current wagers.
- The starting pot for the NashConv target is `potBeforeStreet + sum(streetBets)`.
- Root-incremental payoffs are final stack minus the supplied stack behind.
  Their sum in a rake-free game is the **starting pot**, a constant-sum game;
  they need not individually sum to zero. A symmetric baseline shift can make
  them zero-sum without changing regret or NashConv. Do not confuse this basis
  with old artifacts' net-from-original-hand values.

`board` contains 3/4/5 unique public cards. Flop order is canonicalized within its
first three cards, but turn and river arrival order stays distinct. `ranges`
contain exact `{comboKey, weight}` entries per seat. Weights are finite and
nonnegative; duplicate keys are invalid. Remove blockers/zero support, sort and
normalize. Reject empty support or no compatible private deal. The joint prior
is the product of normalized seat priors conditioned on private compatibility.
No 32-combination limit carries into the new contract.

Canonical identity includes normalized ranges, public root state, unit/rounding
conventions, betting and payoff configuration. It excludes job IDs, requested
time/resource budgets and requested accuracy. Equivalent input ordering is
canonicalized; arbitrary floating-point rescalings are not promised bit-identical.

## Root betting and transitions

`toAct`, `acted`, `lastFullRaise`, and `raises` describe a valid current street,
not a synthesized preflop history. `acted` means acted since the last full bet/
raise; a full aggression reopens the other seat. `raises` counts raises after
the opening wager, and resets on a new street. Invalid/already-closed roots fail.

The street grid has separate `bets` and `raises` for OOP/IP on flop/turn/river.
Sizes are either `{kind:"pot", basisPoints:N}` or `{kind:"to", chips:N}`.
One basis point is 1/10,000. An opening fraction uses the current total pot;
a raise fraction adds that fraction of the **pot after calling** to the current
highest street wager. Fixed sizes are always street-local raise-to targets.
Round fraction amounts to nearest chip, half upward, using integer arithmetic.

Generate check or fold/call, then ascending distinct legal wager targets.
Explicit all-in adds the effective cap; overlarge configured sizes clip to that
cap. Suppress under-minimum wagers unless they are an effective all-in. Calls
may be short; return uncalled excess before advancing a called betting round.
No player raises against an opponent with no chips to match. `maxRaises` is an
optional configured restriction, not a fixed one-raise implementation limit.

Action IDs are `check`, `fold`, `call`, or `wager:<integer target>` and are stable
across adapters. Invalid or off-tree IDs fail without mutating the previous state.
Two matched actions close a street. The rules then request one public card at a
time, reset street wagers/raise state and give OOP first action. All-ins run out
without more betting. A fold terminates immediately; river closure requests a
showdown. Only a separately validated compatible private deal can settle it.
Public rules never read private/future cards to choose an action.

The only supported initial payoff configuration is `{kind:"rake-free"}`.
Unknown payoff kinds fail explicitly. Payoffs are separate from betting/traversal
so later rake cannot be implemented as a cosmetic deduction from zero-sum EVs.

## M0 fixtures and future measurements

- [Reference games](../../data/postflop/reference-v1.json): six tiny independent
  existing-engine traces plus an analytic unequal-stack/effective-all-in case.
  They test rules/payoffs, not strategic convergence. Winner fixtures hold aces
  against kings on a board where the aces make a wheel.
- [Reference host](../../data/postflop/reference-host-v1.json): actual Mac/compiler/
  browser versions, one deterministic reference thread, no performance results.
- [Timing matrix](../../data/postflop/benchmark-v1.json): 24 prespecified cases,
  eight per street. Cover board textures, 20/50/100/200bb-derived stacks, narrow/
  broad/full/suit-weighted ranges, multiple raises and explicit hard cases.

Expand class profiles through the repository's existing exact-combo parser. For
the suit-weighted profile, a combo's weight is the product of its cards' specified
suit weights. For all profiles, remove board blockers and normalize per seat.
Full means every board-legal combo, not a small sampled subset. Matrix amounts
are bb converted to integer chips; `potBb` excludes optional `streetBetsBb`.
Facing-bet cases start with the other seat acted and the outstanding full raise
recorded; zero-bet cases start with neither seat acted.

Correctness checks require exact chip outcomes, probability residual <=1e-6,
reference action-EV discrepancy <=0.0001bb, and strict matching of identity and
schema. M1 must compare native and actual WASM output, not a mock JS adapter.
Later complete-policy response checks use the plan's 0.5%-of-starting-pot target.
An incomplete strategy or an unmeasured benchmark never passes by default.

## M1 implementation boundary

[`postflop-core`](../../postflop-core/README.md) owns the pure rules/payoff code.
Its versioned `inspect`/`replay` adapters return the canonical game, legal actions,
public state, optional validated terminal settlement and memory preflight. Every
reply declares `policyAvailable: false`; no old model is substituted. The TS
schema is [`lib/postflop/types.ts`](../../lib/postflop/types.ts).

`canonicalGameJson` supplies the exact UTF-8 bytes hashed for `gameKey`; consumers
hash that string, not a re-serialized object. `nodeKey` includes the entire public
event trajectory. Normalization rejects unrepresentable positive individual or
compatible joint weights instead of silently dropping their mass.

Input bounds are 1MiB, 16 sizes per grid and 256 replay events. The structural
census stops at 100,000 histories/depth 128; incomplete estimates have null total
bytes/fit status. It never authorizes CFR allocation. Allocator live/peak request
counters, WASM linear memory and whole-process/browser memory are distinct metrics.

`npm run build:postflop-core` regenerates the web binding/WASM and SHA-256 source/
output manifest; `npm run test:postflop-core` checks native and actual WASM parity.
The M0 matrix is preflighted without allocating policies. Its runtime is not a
measured strategy-solve latency.

Timing qualification remains later work: 30 fresh-result repeats per case,
Mac-specific per-case p90/fraction <=10s, separate cold/warm/cached groups,
measured peak memory and quality, and no dropping inconvenient cases. A bounded
preflight may refuse an oversized tree, but must record that failure explicitly.

## Preservation seam

M0/M1 introduce no callers from Practice or saved playback to the new module.
The active manifest, four embedded model identities, two saved catalogs and all
immutable serving bytes remain unchanged. Reuse the native card/evaluator source
through one pure crate with compatibility re-exports, not copied divergent math.
M1 left the separate generated one-street WASM untouched. M7 later retired that
uncalled implementation and its assets; see [architecture](architecture.md#adjacent-modules-and-retired-paths).
The portable core's generated identities and mathematical contract are unchanged.

## M2 river policy and browser session

`RiverSolve` / `RiverSession` solve the entire configured **river** betting tree
with alternating DCFR(1.5,0,2), exact private combos, f64 regrets/averages and
normalized policy rows, and full trajectory recall. River terminal kernels sweep hand strength with exact card-blocker
marginals. The separate flop training variant below can cache all-in
payouts across future boards. Betting
and payout rules remain the shared M1 seams. M3/M4 extend this same implementation
to turn and flop roots respectively, as described below.

The frozen average uses own realization reach, excluding opponent reach from
averaging. Zero-average unreachable rows have a deterministic uniform convention
and are included in evaluation, not an unverified lookup fallback. NashConv
maximizes after integrating unknown opponent cards at each own-card/public-history
information set. Both profile values, both response values/gains, conservation
and probability residuals are measured on the actual served f64 representation.
The strategy fingerprint includes the algorithm, game, update count and frozen
policy bytes. It contains neither training regrets nor requested resource limits.

Only snapshots passing the requested target (core/audit default 0.5% of starting pot) serve
views. Training again invalidates the old key. Views preserve the full public
line, report posterior reach and exact conditional action EVs under that frozen
continuation, and expose terminal range values rather than invented hole cards.
Zero-reach paths remain explorable; unavailable conditioned EVs stay null.

Interactive studies may explicitly request Quick study (2%) or Balanced (1%)
instead of Standard (0.5%). The request ceiling is 2%, not an automatic relaxation
on overrun. The frozen benchmark's original 0.5% gate remains unchanged. Tolerance
is excluded from policy identity. Within one training schedule, equal update
counts produce identical strategy keys and NashConv at any tolerance. The
worker may select a different schedule at Standard. The UI shows
both requested and attained error; qualification at 2% is not qualification at
0.5% or a statement about full-hand exploitability.

`lib/postflop/types.ts` versions start/progress/completion/view/error messages.
The client rejects stale jobs, changed game/strategy keys and out-of-order views.
The worker's `checkpoint()` reports the game, update count and full quality
for policies still above target. Only a qualified checkpoint produces a
strategy key and allows views. Direct `check()` retains its full snapshot
contract, including the strategy key for offline comparison of misses.

Cancel/replacement/unmount destroy the actual worker/WASM instance. The main-thread
ten-second warning continues solving at unchanged quality; it is not a deadline.
Construction, checks and each bounded update remain interruptible by termination.

M6 reuses bounded traversal scratch and skips only mathematically exact-zero
work, retaining the f64 policy identities and quality definition. A session-local
worker cache may reuse an identical frozen game/policy/ordered-path view. Its
UTF-16 payload/key quota is at most 8MiB (also capped at 1/64 of the explicit
working budget); it is separate from WASM allocator diagnostics and is released
on worker termination. Cache misses and oversized entries use the exact core;
errors and unavailable values never become cached strategies. This is not a
cross-game approximate continuation oracle.

An explicit conservative working-memory projection is enforced before table
allocation. Default is 512MiB, with typed refusal rather than game pruning. Actual
allocator high-water and WASM linear-memory measurements remain separate from
total browser memory. The UI times form submission through the first result frame,
including input conversion, worker/assets, solving, qualification and view delivery;
it also displays the worker-only timer separately.

Independent TS pairwise traversal checks profile/response values and every
action EV/history on bounded weighted games. Rust pairwise checks cover all legal
river hand pairs for the terminal kernel. All eight prespecified river games
pass native/WASM policy parity and NashConv in the [M2 pilot record](../../data/postflop/river-m2-validation.json).
These are single fresh-policy pilots, not 30-repeat browser timing qualification,
not unrestricted Hold'em guarantees, and not a full-hand model release.

### Expanded-tree response audit

`RiverSolve::audit_expanded` and its `RiverSession` wrapper borrow two
qualified policies in one module. The audit requires equal root state, ordered
cards, exact weighted rows, chip scale, minimum bet and payoffs. The traversal
checks every shared action ID and chance branch, including zero-reach histories.
It recomputes the base profile and restricted best responses and checks them
against the frozen snapshot. The expanded profile keeps the base probabilities
on shared histories and assigns zero to every omitted action. After the first
omission the opponent follows the expanded reference. The responder may use
all legal expanded continuations. The resulting gain depends on that defense.

For each player the added gain is the expanded best-response value less the
restricted best-response value. Expanded NashConv sums both players’ gains
over the profile. Exploitability in this two-player game is half that sum.
The individual scores allow one specific new first deviation and optimize
continuations. They overlap. For a check-raise, compare the improved check
branch to all original opening choices separately for each hand.

The worker correlates audit messages by job, request, base game and strategy.
Before a second session it checks retained live allocations, the navigation
cache quota, the reference projection at the current lane count and a 16 MiB
scratch allowance against the explicit budget. Rust checks actual scratch
dimensions before allocating the response vectors. Scoped cancellation is
cooperative between synchronous WASM calls. Releasing the temporary session
frees allocations for reuse. The WASM memory high-water mark can remain until
the worker exits. Declines and cancellations leave the base strategy available.
See the [initial browser study](expanded-tree-2026-12-30.md) for the candidate
set, comparison conditions and memory refusals.

An audit can retain one [verified alternative](verified-refinement-2026-12-30.md).
For flops and turns this is the qualified reference itself when its menu
fits the editor and improves expanded NashConv. Its in-game NashConv then
measures the entire reference. For rivers the worker can test up to four
joint additions after the single-size trials. Each trial is limited to
250,000 projected action cells and 512 updates. A joint offer must qualify
in its own game, improve against the same reference and have total expanded
NashConv at most the smaller of the selected tolerance and 0.5% of the pot.
Trial preflight counts the base and reference while both remain live.

The worker finalizes the qualified base and reference with `finish_training()`.
This opt-in, irreversible transition drops regret storage, training runout
tables, packed staging and per-lane training buffers. It keeps the frozen
average, its scales, the evaluation buffers and the policy identity. A
second call is harmless. An unfinished solve cannot be finalized, and
further `step` calls on a finalized solve return `training-finished`.
Shortlisted river trials stay trainable through the expanded quality gate.
The original solve projection and peak counters still include training.
Audit preflight counts retained live bytes and the existing scratch and
view allowances. The WASM linear memory can retain its high-water size.

For a Standard flop the base calls `freeze_for_expansion()`, which can
retain signed f32 regrets on a seeded solve before finalization. Both the
temporary copy and the resident seed must fit the budget. A conventional
audit, an incompatible schedule or memory pressure releases the seed before
cold planning. An audit that still cannot fit returns `audit-unverified`
and preserves the original strategy.

An [adaptive audit](adaptive-refinement-2026-12-30.md) rebuilds its size
selection from the base game in the worker and validates it again at the
client boundary. The warm transfer checks the full root state, ordered
weighted ranges and a strict action-tree extension before writing to a
fresh seeded session. The versioned warm algorithm binds
`warmStart: [sourceStrategyKey, strength]` into the strategy identity.
The native `river` command accepts `warmStartFrom` with the source game,
schedule, iterations, strategy key and strength and verifies the source
before replay. Only a pair of new non-shove openings in an unacted,
raise-free flop with unchanged later streets enables selective training.
The full f64 profile and best-response computations apply to every branch
at each quality check, including branches skipped during training.

Single-reference audit runtime includes preparation, training, qualification
and comparison durations in `auditPhases`. These exclude worker delivery
and scheduling gaps. River screening with additional candidates reports the
whole audit duration only. See the [64- and 128-hand study](wide-refinement-2026-12-30.md).

Activation names both source and destination game and strategy keys. It
validates the restored line before exchanging the two sessions. The previous
strategy stays available for immediate undo. A fresh audit releases the
alternate, and editing the study invalidates the offer. A multi-size change
is applied and undone as a unit.

## M3 joint turn/river extension

The existing `RiverSolve` / `RiverSession` names remain compatible; a four-card
root uses algorithm `exact-turn-river-dcfr-1.5-0-2-f64-v1`. Its average policy
covers every modeled turn history, every supported river and all river betting.
It neither re-solves independent river games nor substitutes terminal equity.
Distinct public trajectories retain distinct policy rows, even when amounts
coincide. Only terminal strength/blocker kernels share exact board contexts.

At a chance node, the traversal masks both holdings containing the arrival card
and weights opponent counterfactual reach by **1/44**, once per private deal.
The traverser's own realization reach is masked but not opponent-weighted.
Turn best responses maximize after summing future arrivals; river responses may
condition on the now-public card. All-in arrivals skip betting; folds stop early.

The compatible view path is an array of action IDs with reserved `card:<integer>`
events at chance nodes. `chanceCards: [{card, probability}]` lists globally
possible arrivals. Probabilities condition on both ranges and the full action
line, sum to one on positive reach, and are null on zero-reach lines. A selected
river masks private support, updates posterior weights and actual path reach
(including past chance probability), and preserves the same frozen strategy key.
No extra solve runs on navigation. Invalid card/action events fail explicitly.

Working storage now uses two flat f64 arrays: regrets and averages. Normalized
policies are depth-local scratch, or bounded node-local rows for frozen views;
there is no full-size third policy table. Hashing streams identical little-endian
frozen bytes in blocks. Lazy normalization preserves alternating traversal
semantics because each information set is visited once before its own update.
The allocation projection conservatively accounts for retained blocked rows,
cached board kernels and scratch; it is distinct from M1's proposed-layout
census. Near-total blocker cancellation uses direct compatible-hand summation
to protect rare conditional EVs. Independent pairwise tests cover both profile
and response values, every action EV/history, chance probabilities/posteriors,
all-in runouts, both actors and exact native/WASM/batch parity. Wider pilot and
browser evidence belongs in the plan, not a claim that all M6 timing gates pass.

## M4 joint flop/turn/river extension

A three-card root defaults to `exact-flop-turn-river-dcfr-1.5-0-2-f64-v1`.
Native and WASM session requests can omit `trainingSchedule` or send
`"classic"` to replay it. Only a flop request can opt into `"wide-flop"`,
with a distinct fingerprint `exact-flop-turn-river-weighted-dcfr-f64-v1`.
The game key, actions, exact cards, EV basis, memory gate and qualification
test are shared. Update counts and trained policies can differ.

For wide-flop training, multiply instantaneous regret by 1/8 for calls,
by `1 / sqrt(1 + target / pot)` for bets or raises (target is the street
total in chips, pot is before the action), and by 1 otherwise. These positive
weights apply only to the training update. After each pair of alternating
walks, discount positive regret by `t^1.5 / (1 + t^1.5)`, negative regret by
0.9 facing a wager or 0.5 otherwise, and the own-reach average by
`(t / (t + 1))^4`, with one-based t. Even unreachable rows receive their
decision-specific discounts. Every qualification walk uses actual chip
payoffs and both full best responses against the frozen average.

The flop-only `"wide-flop-runout"` variant uses algorithm
`exact-flop-turn-river-weighted-dcfr-runout-f64-v1`. It keeps the wide-flop
weights and negative and average discounts. For positive regret it uses
`power / (1 + power)` with `power = t * (1 + (t / 16)^2)`. During training
it can replace chance-only all-in branches with exact per-pair expected
payouts, changing summation order. It stores at most 50 tables per session,
each covering both seats and at most 32 hands per seat. The original
chance walk handles uncached histories, wider inputs, and any inability
to verify all runout counts. The frozen best-response evaluator never
uses these tables.

The flop-only `"wide-flop-dense"` variant uses algorithm
`exact-flop-turn-river-weighted-dcfr-dense-f64-v1`. It extends the same
discounts and conditional all-in tables through 128 hands per seat. Wider
inputs still use the original chance walk. The previous runout algorithm
retains its 32-hand cap, including when explicitly replayed on larger games.
Integer turn-outcome counts may be computed in parallel. The four-lane
matrix reduction may omit blocks of four exact zero reaches.

The flop-only `"wide-flop-extended"` variant uses algorithm
`exact-flop-turn-river-weighted-dcfr-extended-f64-v1`. It applies the same
discounts and conditional tables through 256 hands per seat. For 129–256
hands, preflight also reserves eight bytes per hand per unordered river
board for the wider showdown indexes. A direction that exceeds its index
allowance uses the general sweep. The two older table schedules keep their
original width limits and reduction order.

The [river traversal optimizations](dcfr-traversal-2026-12-20.md)
reuse per-lane scratch for blocker and rank sums. Indexed showdown rows
can skip the tie term only when the original subtraction order yields
zero. Final fold/call responses can reuse masses and accumulate directly
into the parent. Threaded SIMD computes action probabilities for pairs
of hands with separate denominators and a separate last row for odd widths.
These changes leave update order, the configured game and frozen-policy
identities intact.

The [frozen evaluator](dcfr-river-checks-2026-12-22.md) pairs a river
fold and call only when those are the only children and both are terminal.
At the responding player's decision the showdown can supply the compatible
opponent mass for folding. The evaluator retains both action values for
views, takes their policy-weighted sum for the profile and their maximum
for the best response. At an opponent decision it splits reach using the
frozen policy and sums both contributions. All of these operations use f64.
Parallel flop evaluation assigns turn cards as lanes become available
and adds results in the original card order.

On indexed boards with at least 64 hands on each side, threaded WASM
can evaluate two final wagers together when both lead directly to
fold/call. The two SIMD lanes carry separate opponent reaches through
the same blocker additions and rank prefixes. The solver applies each
policy update in the original order and keeps the direct summation
fallback for near-total cancellation. See the [128- and 256-hand browser
measurements](dcfr-extended-2026-12-21.md).

The flop-only `"wide-flop-batched"` schedule has its own algorithm identity
`exact-flop-turn-river-weighted-dcfr-batched-f32x4-f64-v1`. It inherits the
dense schedule's 128-hand table cap and discounts. A call now has regret
weight 1/2 when the largest current street commitment is less than 3/4 of the
pot including the outstanding wager. Larger calls retain weight 1/8.
These weights never change chip payouts.

The flop-only `"wide-flop-batched-extended"` schedule uses
`exact-flop-turn-river-weighted-dcfr-batched-extended-f32x4-f64-v1`.
It keeps these weights and extends the table and batch limits to 256.
Explicit replays of the earlier schedule retain both 128-hand limits.

The flop-only `"wide-flop-seeded"` schedule uses
`exact-flop-turn-river-weighted-dcfr-seeded-f32x4-f64-v1`. It inherits the
extended batched traversal and its 256-hand limits. Before the first update,
[it initializes regrets from showdown equity](dcfr-seeded-2026-12-26.md)
against each player's original weighted range. The seed depends on legal
public cards, private card compatibility and the wager. It contributes
no average strategy mass. Every iteration still visits the full tree.
The planner accounts for the larger of temporary initialization storage
and the deferred average array. The earlier schedules still start at zero.

The flop-only `"wide-flop-compact"` schedule uses
`exact-flop-turn-river-weighted-dcfr-compact-v1` and layout
`shared-betting-geometry-distinct-history-i16-u16-v1`. It keeps the
showdown-based seed and weighted action updates. Signed linear i16
regrets and square-root u16 average masses have independent f64 scales
per public decision. Positive average masses get at least code one.
Normalize the squared codes in f64 for the policy, using uniform play
on empty rows. The row scale cancels. This same distribution feeds the
strategy key, two best responses, profile values, dumps and views.

Each player's walk discounts and packs its own rows once. Positive
regrets share a multiplier before rounding, so the second walk can
normalize the stored positive regrets directly. Rounding can change the
training trajectory and the resulting strategy. Earlier schedules retain
their discount order and replay identities. Each lane stages a bounded
river subtree or a single decision. Chance jobs own disjoint slices and
reduce in card order. The full-width river index supports up to 1,176
rows per seat. Training can reuse integer all-in counts across histories
with the same board, keeping ties separately when needed for odd chips.
Qualification still traverses the full legal card tree in f64.

The flop-only `"wide-flop-accelerated"` schedule uses
`exact-flop-turn-river-weighted-dcfr-accelerated-v1`. It retains the
compact layout, seed, discounts, chance tree and full evaluation. At a
batched river, the common scale cancels during regret matching. Normalize
the positive i16 codes directly in f32, with uniform play when none is
positive. When a single action has all positive mass its probability is
exactly one. Opponent rows are read-only on this walk. The owner stages
only the updated decision, accumulating its two maxima during the update
and packing the new regrets and average masses into the original slices.
Scalar code and four-hand SIMD blocks use the same f32 operations.

On full-width indexes the accelerated training sweep streams the rank
groups, accumulating card-removal totals for lower and tied hands.
The four wager lanes use f32. Check/check and both fold masses use f64
before the owner update. Sparse cancellation falls back to compatible
opponents. Other river shapes keep the general compact path. Threaded
WASM also converts four integer all-in counts at once using the same
four f64 reduction chains as scalar code. No river cards are sampled.
This version can learn a different policy. The original compact schedule
remains available for explicit replay.

The flop-only `"wide-flop-priority"` schedule uses
`exact-flop-turn-river-weighted-dcfr-priority-v1`. It keeps the accelerated
codec and complete two-player walks. On the river it halves the ordinary
weighted increment for a bet or raise whose target exceeds eight times
the current pot. Calls against commitments at least three quarters of
the pot including the wager use 1/4 instead of 1/8. This only affects
training. Chip payoffs and the frozen best-response evaluator stay fixed.

For two or three strategic flop histories the parallel implementation
collects each player's reaches before updating their ancestors. Up to
147 disjoint turn jobs share one queue. For each two-wager river, a job
compares the current strategy value to the best of the five already
priced outcomes, including optimal fold/call responses. It samples
one in sixteen private rows for this estimate, rotating the offset
once per iteration. The per-hand gain is weighted by the acting player's
initial weight and current reach. The opposing reach and public chance
are already in the values. Each job updates its score to 75% of its
previous score plus 25% of this estimate, then the next walk orders
jobs by descending score with ties broken by node ID. All rows and
all cards still train on every walk. The estimate never qualifies a result.

The queue uses the existing 2 MiB chance-job allowance. An unsupported
frontier falls back before altering any policy data. Reductions preserve
the original card order. The [benchmark report](dcfr-priority-2026-12-28.md)
also measures the effect of allowing deviations against a frozen river policy.

The flop-only `"wide-flop-adaptive"` schedule identifies its results as
`exact-flop-turn-river-weighted-dcfr-adaptive-v1`. It keeps the priority
queue, wager weights, table sizes and chance order. On all streets it
doubles the packed seed's regret scale when neither player faces a bet.
This leaves the first policy intact. It discounts prior average mass by
`(t / (t + 1))^3` in place of the priority schedule's fourth power.

At each eligible three-action river opening, the direct kernel computes
the normal regret increments and average from the incoming policy. Before
packing, it matches the updated positive regrets and returns that policy's
expectation of the already computed child values to the parent. Totals
below the smallest normal f32 use uniform play for this calculation.
Fold/call responses and generic walks still return the incoming policy's
expectation. The queue estimate can therefore include this local update.
Only the complete frozen f64 check can qualify the average strategy.

The flop-only `"wide-flop-selective"` schedule identifies results as
`exact-flop-turn-river-weighted-dcfr-selective-v1`. It inherits the
adaptive opening rule and discounts. The first iteration records all
averages. At iterations 2 through 43, a river using the direct five-outcome
kernel adds three times its normal reach-weighted policy to the average
when the sum of its root node ID and the iteration is divisible by three.
Otherwise it discounts just the stored mass scale, preserving the codes.
Both seats use the same group. This deterministic sampling changes the
average strategy. Every regret update still uses fresh payoffs. Other
nodes always record the usual average and all averages update from
iteration 44 onward, independently of the worker's batch sizes.

Adaptive and selective parallel walks with at least 256 hands on the
acting side can dispatch up to three cached flop all-ins in the turn
queue. Each uses four disjoint output slices following the first wave of
turn jobs. The coordinator computes compatible masses once. Each lane
retains the original f64 summation order within a row. The extra job
records and buffers fit the existing 2 MiB allowance. A payoff needing
the asymmetric odd-pot transpose still takes the original path.

The flop-only `"wide-flop-cycle"` schedule uses
`exact-flop-turn-river-weighted-dcfr-cycle-v1`. It extends the selective
schedule for one-raise charts. On deep flops with both stacks at least ten
times the starting pot, it multiplies later-street initial regret scales
by the ratio of the starting pot to the pot entering that street. This
reduces the influence of the strength prior after large bets. Initial
action probabilities and zero initial average mass are unchanged.

The threaded queue allows nine strategic flop histories and eleven
cached forced runouts within an 8 MiB job allowance. It groups jobs by
public turn card, then by node, and still sums the values in each history's
original card order. It uses no sampled priority hint. Unsupported shapes
fall through to the existing chance traversal before any table updates.
Every private combo, strategic history and legal arrival remains in the
game. An all-in on the turn with fewer than one in eight opposing rows
nonzero can read the transposed counts for each nonzero row, retaining
the four f64 reduction chains. The dense path handles ties requiring
separate counts, unavailable transposes and broader reaches.

Two more river shapes can train directly on packed rows. When only
check and shove are available the solver still records each average
every iteration. When a regular opening allows a raise to all-in,
the ordinary bet has three distinct responses. Only the chips from
the fold branch contribute to fold value. The solver includes both
additional showdowns and the bettor's final fold/call decision. This
shape uses the same rotating average weights as selective training.
Regret updates still use fresh payoffs for both players on every pass.
For certification, forced flop runouts may use the prepared integer
win/loss and tie counts for all ordered deals with f64 weighting. A
missing count table falls back to card-by-card f64 evaluation. Any
subtree with strategic choices retains both complete best responses.

The flop-only `wide-flop-learned` schedule has identity
`exact-flop-turn-river-weighted-dcfr-learned-v1`. The [fitted action
prior](learned-policy.md) initializes regrets and the realization-weighted
average once. It has no role in hand evaluation or best responses. This
schedule uses the cycle queue and enables the active cache described below
only with automatic all-ins and more than half a pot behind. Its strategy
key includes the model SHA-256 after the algorithm identifier, followed
by the iteration count and the same packed digest used by active. A replay
must match the strategy key. Existing algorithms retain their identities.

The separate `wide-flop-conditioned` schedule uses
`exact-flop-turn-river-weighted-dcfr-conditioned-v1`. Its [learned
policy](conditioned-policy.md) uses public betting history and both
players' realization reaches. The initializer fills both packed tables in
one pass and reserves strength scratch while both are live. It uses the
same cycle queue and active-cache rules as the original learned schedule.
The strategy digest identifies the conditioned model bytes, independently
of the original learned weights. The two algorithms cannot replay each
other's strategy identities.

The worker accepts `initialization: "learned"` or
`initialization: "conditioned"` on start and preview for
eligible compact flop layouts. Explicit requests use the requested schedule
or fail preflight. Automatic selection can fall back within the same game
and memory budget. A failed exact check always requires more refinement.

The flop-only `wide-flop-active` schedule has identity
`exact-flop-turn-river-weighted-dcfr-active-v1`. It extends cycle training
and backs up the freshly updated opening policy on flop and turn decisions
using the child values just computed. The recorded contribution still
uses the policy played on that walk.

For supported flop trees, a job is one complete turn subtree for a given
flop history and updating player. Both serial and parallel workers assign
the same indices before sorting. Updates 1–44 refresh every job. On
updates 45–119, a job may reuse its previous value only if the other
player's marginal reach on the flop line is at most 1% before dealing
the turn. Index parity alternates the eligible half. Each entry stores
a conditional f32 value per hand. The solver recomputes blocker-compatible
mass from the current opposing range. Missing support for a currently
reachable hand forces a fresh walk. A job cannot skip consecutive updates.
Discounting positive regrets uses actual visits. On returning to a deferred
job, the average discounts across both updates and approximates the
missing reach using the current reach. Every job runs from update 120 on.
The plan reserves 5 MiB for persistent caches in addition to the 8 MiB
queue. A failed preflight can use a smaller training layout.

The cache is never consulted by the frozen evaluator. The full f64 check
includes all hands, public arrivals and branches, even at an intermediate
checkpoint. Eligible check/two-bet rivers without raises share terminal
work across wagers. The verifier still validates each normalized row.
The active strategy digest commits to little-endian 16-bit average codes
and the zero-scale flag, with separate packed chunk and root domains.
Nonzero common scales cancel during normalization. Older schedules retain
their normalized f64 digests and replay rules.

In the frozen audit a forced chance subtree with no strategic rows
produces the same profile and best-response values. Compute this
vector once for that seat. Other subtrees retain the full response
maximization. The WASM SIMD decoder normalizes pairs of rows in f64
using the same per-row sums, divisions and uniform fallback.

With 64 hands per seat up to the schedule's cap, a compiled blocker index and two distinct
wagers followed by fold/call at both river openings, training prepares all
opposing reaches together. [One rank and blocker sweep](dcfr-five-outcomes-2026-12-25.md)
prices check/check in f64 alongside four f32 lanes for two bets we face
and two calls we receive. It reuses the existing per-lane buffers. Empty
check reaches skip the f64 calculation. Single-opponent and zero-payoff
shortcuts retain their previous f64 arithmetic where applicable.
Near-total blocker cancellation uses direct f64 summation over compatible
nonzero hands. The scalar implementation follows the same arithmetic.
Other shapes retain the general kernels. The cutoff for a compiled index
uses a fixed 96-byte header allowance on this schedule. The plan reserves
32 additional bytes per seat and unordered river board so that 32-bit and
64-bit pointers select the same training arithmetic. The f32 approximation
can still perturb low-reach values. The three dense batched schedules
store f64 regrets and averages. Every schedule evaluates the complete
frozen strategy in f64. The training estimate never participates in the
stopping test.

The three dense batched schedules finish discounting each player's average on that
player's own walk. Regrets are discounted on the second walk after their
last read. Zero-reach skips apply both rules. Where up to five flop
histories lead to turn decisions, a threaded solve can dispatch those
turns through one queue per player. Each job owns disjoint rows and
returns a separate value vector. Reductions still follow the ordered
cards in each history. At most 245 jobs use the 512 KiB successor-capture
allowance after the prior views have been cleared. The range widths bound
how many histories can fit. When the queue would exceed its allowance,
the solver falls back to per-history dispatch before changing any rows.

All batched schedules use a parallel reduction for the frozen strategy key.
Each chunk of 4,096 public nodes has a SHA-256 digest covering its domain,
node and cell boundaries, and policy data in canonical order. Active uses
the packed representation described above. Earlier versions use normalized
f64 probabilities. The outer SHA-256 includes the game, algorithm and iteration header,
the root domain and partition sizes, and chunk digests in node order.
Workers take the next available chunk and write its result at the original
index. Changing lane count preserves the key. A missed checkpoint can omit hashing
but still validates every policy row. Scratch and digest storage are
included in the working-memory plan.

The browser selects weighted training for all-in-enabled flops with at
least 16 live combos per side and both stacks at least ten times the
current pot. Using the larger live range, it tries `"wide-flop-runout"`
through 32, `"wide-flop-dense"` at 33–128, and `"wide-flop-extended"` at
129–256. A miss at the original lane count keeps `"wide-flop"`.
Both preview and start perform the same preflight.

Above 256 hands in the larger range, the browser tries selective training
for the same Standard tree conditions as seeded training below, with
at least 64 live hands on **each** side. It tries the eligible threaded
lane counts in descending order even when serial f64 exceeds the budget.
If none fits, the original `"wide-flop"` budget checks still apply.
The [selective schedule](dcfr-selective-2026-12-29.md) first checks after
88 iterations through 512 hands, 98 through 1,024 and 106 above that.
Explicit [adaptive](dcfr-adaptive-2026-12-28.md) and priority solves retain
their initial intervals of 88/100/108 and 100/108/116 respectively.
These intervals are empirical. All three schedules use the same rule for
subsequent checks as accelerated, compact and seeded solves.

The worker recognizes the
[one-raise chart tree](deep-heads-up.md#choosing-the-betting-menu) at a
target of 0.5% or tighter. This path recognizes a fresh OOP flop with equal
stacks, a 1 BB minimum bet, 33% among the flop openings, 50% turn and
75% river grids with no explicit later raises. Effective shoves use either
the global flag or, for a 5 BB pot, explicit root-stack targets for openings
and flop raises. The latter targets clip to the remaining effective stack.
This path permits uneven and narrow ranges, up to 1,176 live combos per
seat, without a minimum stack-to-pot ratio. If serial f64 is over budget,
the worker can also try serial packed training after the eligible threaded
plans. Preview and start require an identical game and budget throughout.
With global all-ins and more than half a pot behind, the worker tries
[active training](dcfr-active-2026-12-31.md) before cycle and selective.
On active, the first full check is at 124 updates above 256 combos in
either range. For narrower inputs it is at 108 below 1.25 pots behind,
104 above two pots, and 92 in between. With explicit flop shoves and raises limited to
the flop, it keeps cycle up to twenty pots behind and selective above
that threshold. Active required more updates on the single-raised games.
At Standard, with more than 512 combinations in the wider range and at
least ten pots behind, these single-raised games first check at 110 and
170 updates respectively. The checkpoint changes when the solver tests
the strategy. A failed test always schedules another exact check.
On a Standard chart with at most half a pot behind, up to 256 combos per
seat and up to ten million projected cells, the first exact check is at
32 updates. After a miss, the measured gap schedules another check no
later than the original first checkpoint. With one to two pots behind,
up to 256 combos per seat and more than ten million projected cells, the
cycle schedule starts full checks at 104 updates on Standard charts. In
the two measured games the earlier check at 88 was unsuccessful. A miss
never relaxes the target.
The same full f64 response check covers all legal branches of the frozen
game. This selection changes neither the core wire format nor the replay
identity of existing schedules.

Before the runout, dense or extended option the worker tries `"wide-flop-seeded"`
for threaded Standard solves with 64–256 live combos per seat, at least ten
million projected cells, no raises and one configured ordinary river bet
per seat. Fixed bets below the minimum or at least the shorter stack are
excluded. The actual legal actions are checked separately at each arrival.
A memory miss retries dense through 128 hands or extended through 256
at the same lane count, then the original weighted schedule. Seeded
checks start at 112 updates. After a miss with measured
gap ratio `r`, estimate the next check at `t × r^(1/1.6)`, rounding extra
updates up to a multiple of four bounded to 4–96. A miss always continues
training.

The same Standard conditions also admit 32–63 live combos on **both**
sides at eight million projected cells. These narrower solves use the
ordinary f64 river path and the existing equity seed. The first check is
at 160 updates. Later checks estimate `t × sqrt(r)` with the same rounding
and bounds. If seeding exceeds the budget, the worker retries the
width-appropriate runout schedule. The audit planner checks its own game
against the remaining budget at the already initialized lane count.

For Standard or tighter targets (at most 0.5% of pot), a dense or extended plan with
at least ten million projected combo-action cells gets its first exact check
after 128 updates. After a miss at update `t`, the worker uses the measured
ratio `r = NashConv / requested target` to estimate the next check at
`t × r^(2/3)`. It rounds the additional work up to a multiple of eight
and bounds it to 8–96 updates. This empirical estimate schedules work only.
The worker keeps training on a miss, including when convergence slows or
reverses. See the [sustained browser measurements](dcfr-sustained-2026-12-20.md).

Other table-backed solves check after 64 updates and wait another 64 after a miss,
shortening the interval to 32 when NashConv is at most 1.4 times the
target and 16 at or below 1.1 times. Only an actual pass serves a policy.
See browser measurements and replay for [16–32 hands](dcfr-runouts-2026-12-19.md)
and [64–128 hands](dcfr-wide-2026-12-19.md).

One average policy covers the complete configured game. Chance integration uses
**1/45** for the turn and then **1/44** for the river per compatible private deal.
Each arrival excludes private hands containing a board card. In uncached all-in
training branches with no decisions left, the final board mask removes
both runout cards after the two chance divisions. Future decisions stay below
their public arrivals in the tree; earlier best responses integrate hidden
future cards before maximizing. The existing `card:<integer>` path events and
qualified-key/cancellation contracts are unchanged.

Storage layout `shared-betting-geometry-distinct-history-lazy-f64-v2` shares immutable,
card-independent betting geometry across board arrivals. Each ordered public
trajectory retains a unique node and policy offset, including reversed turn/
river orders ending on the same board set. Geometry's dummy board is used only
to build legal betting shapes; values and served states use actual board contexts.
Shared exact private support and session-local board-set strength/blocker kernels
remove redundant storage/evaluation without changing the game. No suit symmetry,
hand bucketing or policy-state merging is applied. The compact layout
uses the same histories and geometry with the packed cells described above.

Implementation-specific `postflop_solver_plan(json, 0|4|8|10)` preflight includes
all retained root rows across ordered arrivals (including subsequently blocked
rows), exact node capacity, shared geometry,
public metadata, exact board kernels and scratch before allocating strategy
arrays. Compact preflight also counts scales, per-lane staging, full-width
indexes, all-in counts and the larger of seed and solve storage.
Optional bounded chance-branch execution shares immutable data and splits only
disjoint policy slices; original child-order summation preserves exact keys and
response results. Extra per-lane scratch is included in the chosen plan. Browser
feature/budget checks retain serial execution when the pool is ineligible;
asset/init failures remain errors. Runtime `computeThreads` is 1, 4, 8 or 10.
See [build and execution details](../../postflop-core/README.md#exact-bounded-execution-backends).
Snapshot diagnostics distinguish `nodes`, `geometryNodes`, ordered
`boardContexts` and cached `boardKernels`. Native/worker phase timers distinguish
preparation, training, freeze/profile/response qualification and first view;
timings remain outside deterministic policy identity. Native maximum RSS,
allocator requests and retained WASM linear memory are different measurements.

The [M4 record](../../data/postflop/flop-m4-validation.json) includes broad-range
and full-support qualified conditional games, independent pairwise flop audits,
exact-cache fingerprint preservation and all prespecified flop preflights.
Several unchanged large trees still refuse 2GB and the broad accepted pilot
exceeds ten seconds. M4 establishes complete-game correctness/quality for
accepted configurations, not unrestricted trees, M6 performance or full-hand GTO.

## M5 study workflow

`PostflopStudy` in `lib/postflop/session.ts` owns one editable draft, one transport
and a stable observable state. `RiverWorkspace` renders it; React does not own
parallel copies of the solve/path state. Input edits terminate computation and
invalidate values while retaining the line. Starting a fresh solve pins the
new result, then checks retained events against that policy. Only explicit
off-tree action/card failures permit fallback to the longest valid prefix;
the unavailable suffix stays visible as **not applied**. Bad identities, malformed
data and numerical failures are errors, never an excuse to invent a prefix.

All root factors in v1 are editable, including minimum opening bet, seat/street
sizes and an optional raise limit (blank means null). Fresh roots still require
the full-raise increment to match the opening minimum; invalid histories are
not silently repaired. Arbitrary supported stacks require no model or manifest.
Adding a size at a decision revises that seat/street's configuration, invalidates
the old strategy and requires an explicit fresh solve. It does not score or
pretend to cover an off-tree action using the previous policy.

Future-card replacement stays within the pinned complete game and checks the
remaining line without retraining. Action/navigation requests are guarded
synchronously, so another click cannot append an event while a view is pending.
Normal replies must match the requested path exactly; restoration may return
only its prefix. Out-of-order/duplicate replies cannot alter the current study.
Cancelled or failed solves retain inputs and history; Retry preserves the target
and budget and creates a fresh worker when necessary.
The client first-result timer waits for retained-line checking and a usable
result frame, rather than stopping at a root snapshot while controls are pending.

For chance/terminal replies the worker supplies the closest preceding decision
as `review`, with its actual board and identical strategy key. At most one exact
decision view is cached in the worker, avoiding the common redundant read. The
UI keeps the completed history/matrix and deselects its combo controls; retained
values are explicitly labeled as that earlier decision rather than pairing them
with a later board. Posterior masses are scaled only for relative-weight display;
frequencies, EVs and the frozen policy are unchanged. Any positive combo support
remains inspectable rather than being discarded at a 0.1% display cutoff.

Transport validation checks schema/keys, requested accuracy/resource limits,
quality totals/residuals, action vectors, full private support, finite/nullable
EVs, posterior/chance sums, actual public boards, chip conservation and review
ancestry before rendering. Field errors are announced and linked to their inputs;
asset/crash/refusal errors have explicit recovery controls. Existing full-hand
study is lazy-loaded separately; Practice and immutable saved playback retain
their prior runtime and identities. M5 changes no Rust mathematics or WASM bytes.
