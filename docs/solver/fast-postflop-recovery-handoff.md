# Native CFR-D recovery handoff

**December 14 update** — The [completed investigation](cfrd-recovery-2026-12-14.md)
includes the frozen failure fixture, replacement recovery, independent checks
and the decision on scaling. The steps below preserve the original experiment.

Keep dense DCFR for games that fit. This milestone investigates bounded-memory recovery in the native CFR-D example. Keep the public solver, Practice, saved studies, and browser artifacts outside the experiment. The [December 12 receipt](../../data/postflop/sequence-flop-validation-2026-12-12.json) is the baseline.

## Reproduce the high-card failure

From the repository root on macOS, build before measuring and run without concurrent compilation or benchmarks. The runner uses fresh processes and records the dense control separately.

```bash
cargo build --release --manifest-path postflop-core/Cargo.toml --example cfrd_trunk --features allocation-tracking
run_dir=$(mktemp -d)
node scripts/postflop/cfrd-pilot.mjs --spots flop-fresh-high --updates 512 \
  --child-solvers sequence-form --child-max 2048 --repeats 1 > "$run_dir/baseline.json"
printf '%s\n' "$run_dir/baseline.json"
```

The fixture is Ac Jd 7h with two exact weighted holdings per seat, a 2bb pot, 2bb stacks, 1bb opens and all-in, and zero raises. Check `gameKey` and `recipeKey` against the receipt before comparing values. The prescribed budget is 512 complete trunk updates with discounted averaging, best-response protection, and the cut before river chance.

| December 12 checkpoint | Recorded result | Required gate |
| --- | ---: | --- |
| Whole-game NashConv | 0.0086666451bb | At most 0.010bb (0.5% of starting pot) |
| Training children | 6,021,120 LP successes, zero fallbacks, worst error 2.664e-15bb | Error at most 0.002bb, zero child gate misses |
| Recovery gadget | 4 cap hits, worst error 0.0003218575bb | Error at most 0.0002bb, zero hits |
| Per-hand counterfactual value excess | 58 hits, worst excess 0.0002343973bb | Excess at most 0.0002bb, zero hits |
| Conservation residual | 8.882e-16bb | At most 1e-10bb |

Keep both DCFR caps at 2,048 updates. The receipt has `qualified: true` for NashConv and `qualityPass: false` for the combined verdict. It does not establish whether the protected constraints are infeasible or the DCFR recovery stopped too early.

## Isolate and compare recovery

- **A, reconstruction.** Freeze and hash the trunk policy, weighted counterfactual summaries, and exact reaches. Version recovery separately. Compare the existing DCFR Take/Follow recovery with a checked sequence-form recovery or a minimum-slack feasibility diagnostic on the same inputs. The current [LP adapter](../../postflop-core/examples/support/sequence.rs) handles river-only children. Account explicitly for chance at the pre-river cut and retain every legal arrival, blocker, compatible mass, and zero-own-reach constraint. Start at [the recovery implementation](../../postflop-core/examples/support/cfrd.rs#L736).
- **B, independent validation.** Independently evaluate the actual reconstructed strategy rows for both seats under the original game. Recompute profile values, best responses, NashConv, conservation, and all per-hand safety checks. Extend the [pairwise response tests](../../postflop-core/tests/cfrd_trunk.rs) and [recovery checks](../../postflop-core/tests/reconstruction.rs). Report NashConv and the combined verdict separately.
- **C, profiling and allocation.** Measure tree construction, LP assembly, solving, and recovery separately. Reuse immutable geometry and payoff kernels with bounded scratch. Recompute reach-dependent values. Report full-process time, controlled allocation peak, and native peak RSS for matched runs. The high-card reference took 108.86s, 2,147,507 controlled bytes, and 5,881,856 RSS bytes. Its separate dense control took 0.477s, 17,379,279 controlled bytes, and 20,283,392 RSS bytes.
- **Lead, integration.** Pin the inputs, method versions, and resource limits before running. Serialize measurements and retain raw receipts including errors and cap hits. Use dense controls for comparison and never as continuation inputs. Distinguish a numerical failure, a budget exhaustion, and infeasibility supported by a checked certificate. Report an unresolved result when the diagnostic cannot establish feasibility or infeasibility.

## Decide whether to scale

Advance only when the reproduced failure is isolated, the chosen recovery passes every unchanged gate on the frozen high-card fixture, and matched time and memory support a bounded next experiment. Recheck the paired, connected, and monotone controls. Then test preselected unseen boards, broader weighted support, raises, and recursive cuts in that order before attempting an oversized tree. Keep any failure or refusal in the report. Browser integration requires separate whole-policy and browser checks.
