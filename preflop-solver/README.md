# Native poker solver crate

Despite its historical name, this crate contains push/fold solving, the native
experimental Practice runtime, exact public-belief postflop solvers and offline
research tools. General browser-local solving lives in the separate
[`postflop-core`](../postflop-core/README.md), not this model-based runtime.

## Entry points

| Use | Implementation or command |
| --- | --- |
| Current web runtime | `practice-policy-server`; [architecture](../docs/solver/architecture.md) |
| Accepted saved games | `solved-spot`, `solved-flop-export`, `solved-flop-verify` |
| Structural size estimate | `solved-spot-audit`; no strategy-quality claim |
| Bounded exact-flop research | `solved-flop-pilot`; no automatic activation |
| Native joint turn/river solving | `turn-river-pbs-solve`; supports JSON input |
| Algorithm checks | Kuhn/Leduc implementations and release tests |
| Heads-up push/fold | `solve`; [artifact provenance](artifacts/README.md) |
| Historical full-hand research | `blueprint`, neural/response commands; [retained findings](../docs/solver/research-findings.md) |

Use the command dispatcher/help in `src/main.rs` for the complete current flag
surface. Its research commands are not a standing instruction to launch them.

From the repository root:

```bash
cargo test --release --manifest-path preflop-solver/Cargo.toml
cargo build --release --manifest-path preflop-solver/Cargo.toml
preflop-solver/target/release/preflop-solver --help
```

The app's `npm run build:solver` builds this binary. Saved-game reproduction
commands and their verification limits are in
[the saved-study contract](../docs/solver/solved-spot-library.md).
The root package scripts remain the authority for application checks.

## Rules and representation

```text
card = rank * 4 + suit
rank: 0 = 2 ... 12 = A
suit: 0 = clubs, 1 = diamonds, 2 = hearts, 3 = spades
combo_key = high * (high - 1) / 2 + low
```

These identities match `lib/cards.ts`. The button posts 0.5bb, acts first
preflop and last postflop; the BB posts 1bb. Native betting amounts use
street-local raise-to targets, with total commitments tracked separately.
Changes must preserve the corresponding TypeScript/transport contracts.

Exact turn/river traversal integrates compatible hidden hands and future cards
before maximizing a response. Different solver reports historically used
different conventions for half versus summed unilateral gains. Inspect field
definitions; do not treat identically written bb thresholds as interchangeable.

## Outputs and safety

Serving artifacts contain frozen average policies, not training regrets.
Checkpoint/schema/config hashes bind resumable research state; mismatched
settings or binaries must not be relabeled to bypass resume checks. Retain the
previous completed checkpoint when an atomic write is interrupted.

Large runs and checkpoints stay in ignored `neural/runs/` or an explicitly
selected external directory. [Local safeguards](../docs/solver/local-blueprint-runbook.md)
cover sampled resource stops. [Cloud safeguards](../docs/solver/cloud-blueprint-runbook.md)
do not authorize paid provisioning.

The active 20bb model remains experimental; 50bb/100bb full-hand candidates were
not released. Sampled push/fold equilibrium evidence does not validate ordinary
open/call/raise or multi-street strategies. Independent response evaluation is
required for the actual policy, and stability alone is not equilibrium proof.

## Current direction

Follow the [general postflop implementation plan](../docs/solver/general-postflop-implementation-plan.md),
not dated neural fitting schedules. Its portable browser/native mathematics
module is planned, not an existing replacement for this crate. Preserve the
live runtime and immutable accepted artifacts until an explicit migration passes
its checks. [Software provenance](neural/OPEN_SOURCE_SOFTWARE.md) remains relevant
to retained neural tooling, even though new training is not part of that plan.
