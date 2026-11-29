# Optional paid-compute safeguards

The current solver direction is browser-local computation. This file preserves
operational safeguards for the retained tabular cloud runner; it is **not
authorization to provision, spend, train, or delete a server**.

Dated instance recommendations, prices and iterative launch schedules were
removed. Their original context is available at
`git show 10cf425d9:docs/solver/cloud-blueprint-runbook.md`.
Verify provider availability/pricing again if a paid run is later requested.

## Required decisions before provisioning

- Obtain explicit provider/account, machine shape, total budget, currency and
  runtime authorization. Include taxes, disks, snapshots, storage and transfer.
- Measure a matching local pilot's throughput, memory and checkpoint/reload cost.
  More vCPUs do not automatically accelerate a serial training chain.
- Establish an independent external deletion/watchdog procedure and verify it.
  In-server shutdown, a solver deadline or a process guard does not prove billing
  has stopped. The checked-in research runner does not provision/delete servers.
- Pin the source commit, release binary, checkpoint schema, training fingerprint,
  independent seeds and verification procedure before a launch.
- Make the last complete checkpoint retrievable before authorizing destruction.
  Do not use root passwords or permanent credentials in the browser/repository.

No cloud server or automatic server-deletion system is created by these docs.

## Preflight and execution contract

Use `preflop-solver/neural/cloud_blueprint_run.py --help` for the actual flag
surface. Start with a dry run and an explicitly chosen new output directory.
The [local safeguard reference](local-blueprint-runbook.md) explains resource
monitoring; its macOS values are not Linux memory guarantees.

The runner binds the actual binary/settings to its manifest and refuses an
incompatible resume. Current checkpoint schema must come from code and the
checkpoint, not an old title or guessed version. Preserve an old checkpoint's
original binary if reproducing that lineage; never relabel its schema.

Choose checkpoint cadence deliberately: frequent full-table writes can dominate
disk/time, while infrequent writes increase restart loss. Diagnose reload,
freeze/export and evaluation memory independently from training memory.

## Inspect outputs, not just exit status

Retain the run manifest, per-seed logs, compact summaries, completed checkpoints,
and immutable artifact identities. Inspect completed iterations, early stops,
export scope, trained/exported row counts, schema, policy/config hashes and
verification status. Truncated/partial postflop exports are diagnostic outputs,
not deployable complete policies.

The runner validates required output freshness and streams completed artifacts
to verify canonical hashes. An evaluation retry may retain an earlier immutable
checkpoint; it must not masquerade as new training. SIGINT/SIGTERM handling and
resource-stop behavior are tested, but no process manager guarantees indefinite
progress or stops provider billing.

## Comparison and promotion

Keep seeds independent. Compact sidecar aggregation avoids loading huge policy
tables merely to compare roots. The standalone comparator is useful for small
or preflop-only artifacts:

```bash
npm run preflop:compare-blueprints -- <seed-a.json.gz> <seed-b.json.gz> --require-pass
```

It materializes JSON; do not use it casually on multi-gigabyte exports. Root
stability/deviation checks are not full-game exploitability. Match reached
states, evaluate the actual frozen policy and keep value-confidence/storage
checks separate before proposing any activation.

This reference intentionally contains no "next authorized paid stage". A
future paid experiment needs a new explicit decision and current measurements.
