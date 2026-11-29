# Local research resource safeguards

This reference documents the retained tabular research runner, not the new
browser solver and not an active training schedule. Follow the
[general postflop plan](general-postflop-implementation-plan.md) for current work.
The dated September launch/checkpoint sequence is recoverable from Git at
`10cf425d9`; its resource limits are not recommendations for the new 2GB goal.

## Before an explicitly authorized run

1. Inspect `cloud_blueprint_run.py --help`, the actual binary/config and output
   directory. Despite its name, that Python runner can run locally.
2. Start with `--dry-run`. Fix explicit memory, wall-time and disk-reserve limits
   before launching. Account for other applications and checkpoint reload/export,
   not just expected training arrays.
3. Leave large artifacts under ignored `preflop-solver/neural/runs/` or a selected
   external directory. Preserve the small manifest, summaries and binary digest.
4. Run seeds sequentially when parallel copies exceed the machine's budget.
   Independent seeds are not a reason to merge regret tables.

```bash
python3 preflop-solver/neural/cloud_blueprint_run.py --help
```

## What the limits actually mean

- `--max-worker-memory-gib`: macOS physical footprint includes compressed
  memory; Linux measurement includes RSS plus swap. Installed RAM is not free RAM.
- `--max-worker-minutes`: wall time per seed, including decode/evaluation/export.
  Sequential seeds can consume multiples of that time.
- `--minimum-free-disk-gb`: despite its old name, the unit is GiB.
- Resource monitoring samples at 250ms. Stops signal the owned worker group,
  escalate if necessary, stop peers and prevent queued seeds from launching.
- Missing measurements fail closed after the runner's bounded retry behavior.
  Peaks and stop reasons are retained in `run-manifest.json`.

These are sampled stops, not kernel allocation caps or protection against every
memory-pressure spike. Inspect actual footprint; a node-count projection alone
is insufficient. The new browser module needs its own allocation accounting.

## Checkpoints and resume

The native writer streams an atomic temporary MessagePack/gzip checkpoint.
Interrupting a write preserves the previous completed file, not work since that
checkpoint; this does not guarantee power-loss durability. Resume a completed
checkpoint, never a partial `.tmp` file.

Keep checkpoint schema, binary SHA-256, immutable settings and training
fingerprint together. Use a fresh output directory for a different lineage.
Evaluation-only replay must preserve its declared provenance; exact replay
compares the same evaluation settings. Do not raise a memory stop or restart an
unchanged memory-stopped job automatically. No watchdog restart is implied.

## Focused runner checks

When changing the runner, its focused tests are:

```bash
cd preflop-solver/neural
python3 -m unittest test_cloud_blueprint_run test_worker_resources -v
```

These tests include process termination and checkpoint/resource behavior; they
are not strategy-quality qualification. A successful exit or completed artifact
is not activation. See [retained findings](research-findings.md) for the limits
of root diagnostics and the distinction from full-game response evaluation.
