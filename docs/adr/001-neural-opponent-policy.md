# ADR 001: Why the legacy full-hand path used frozen neural policies

Status: historical decision retained for the existing experimental runtime;
superseded as the forward solver direction by the
[general postflop implementation plan](../solver/general-postflop-implementation-plan.md).

The earlier tabular full-hand information-set corpus exceeded practical memory
and hosted-storage budgets. A bounded, matched three-seed Leduc comparison
favored the tested Deep CFR configuration over the tested NFSP configuration
in mean exploitability, fixed-leak value and training cost. That motivated
compact frozen average-policy weights, with separately gated opponent response
and value estimates. It did not validate no-limit Hold'em or prove neural
methods universally superior.

The original browser-inference/deferred-activation design subsequently evolved
into the server-side Rust continual-resolver path. Its current serving schema,
activation status and confidence caveats are defined by the checked-in manifest
and [runtime architecture](../solver/architecture.md), not by this old proposal.
The previous statement that no full-hand manifest was active is historical.

The useful decisions remain: pin policy/component identity for a hand; separate
strategy quality from value uncertainty; retain fail-closed missing-data
behavior; and avoid requiring a hosted database for compact immutable weights.
The new general study solver is allowed to replace internals without treating
the old neural architecture as a universal constraint.

The complete original alternatives, Leduc metrics, binary envelope and promotion
proposal remain recoverable with `git show 10cf425d9:docs/adr/001-neural-opponent-policy.md`.
