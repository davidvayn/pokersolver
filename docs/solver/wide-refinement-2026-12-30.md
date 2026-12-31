# Wider flop solves and expanded-tree refinement

December 30, 2026 · [Raw trials and fixtures](../../data/postflop/wide-refinement-2026-12-30.json.gz) · [Earlier 32-hand study](verified-refinement-2026-12-30.md) · [Worker contract](postflop-core-contract.md#expanded-tree-response-audit)

## Game and quality check

These are the [saved 100 BB games](../../data/postflop/dcfr-wide-2026-12-19.json) on A♣ J♦ 7♥ with a 2 BB pot and 64 or 128 weighted combinations **per player**. The Custom menu allows a 1 BB bet and all-in on each street with zero raises. The audit adds a 3 BB opening bet (150% pot) on the flop for both players. That expands the public tree from 338,654 to 561,218 nodes. All legal turn and river deals remain in play.

The worker qualifies the original strategy at Standard, trains and qualifies the expanded strategy, then evaluates the original against best responses in the larger game. The expanded strategy supplies responses after a new bet. **Use verified menu** activates that same expanded strategy without training a third time. Its own double-precision best-response score therefore measures the activated strategy in the entire audited tree. The 0.5% limit applies to the **sum** of both players' deviation gains, or 0.01 BB. The result covers this finite menu only. Extra raises and other sizes would require another audit.

## Production browser trials

The 64-hand workflow met both targets on all three runs. Each row shows independent medians across three fresh workers. Stage medians can come from different trials. Total time starts just before worker creation and stops at delivery of the activated policy. It includes initialization, the original solve, expanded audit, qualification and activation. Input, rendering, user decisions, later navigation and the pause between widths are outside this interval.

| Hands per seat | Original solve | Audit | Activate | Total | Total range | Expanded NashConv before → after |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 64 | 2.484 s | 4.519 s | 0.58 ms | 6.855 s | 6.722–7.597 s | 0.51873% → 0.49937% |
| 128 | 5.250 s | 9.466 s | 0.72 ms | 14.717 s | 14.180–15.599 s | 0.48503% → 0.46927% |

Each width returned identical strategy keys and scores across its three trials. The 64-hand solver used 148 original and 160 expanded updates. The activated policy's two deviation gains were 0.00530566 and 0.00468168 BB, totaling 0.00998735 BB. This narrowly clears the limit. The 128-hand solver used 136 and 140 updates. The original 128-hand strategy already qualified in the expanded tree with this reference and activation reduced the score further.

| Audit phase, median | 64 hands | 128 hands |
| --- | ---: | ---: |
| Preparation | 174 ms | 284 ms |
| Reference training | 3,847 ms | 7,877 ms |
| Exact qualification | 230 ms | 561 ms |
| Strategy comparison | 261 ms | 676 ms |

The phase timers exclude work outside the calls, including scheduling and delivery. The slowest sampled navigation round trip was 0.67 ms at 64 hands and 2.06 ms at 128. The checks cover first and repeated requests after a check, the check-check chance view and first and repeated turn views.

The machine was an Apple M5 with 10 CPU cores and 16 GiB of memory. Headless Chrome 159 ran the production threaded WASM with 10 compute lanes. Each width had a 70-second pause before its three consecutive runs in the same browser process. No tests or builds ran during measurement. The raw archive also includes a mixed-width pilot with the intermediate worker after compilation. Its three 64-hand results were 14.10, 14.07 and 15.64 seconds. A later isolated trial of that build took 6.99 seconds. The measurements support a fresh-spot result on this laptop. Sustained performance under load can vary substantially.

## What changed

- The worker returns training memory to the allocator once each policy qualifies. It releases regrets, temporary buffers and cached training payoffs. Frozen averages and evaluation buffers stay live for exact comparisons, navigation and undo.
- The expanded flop has five ways to reach turn decisions, including check-check and the four ordinary bet-call lines. Where all five fit the existing 512 KiB allowance, training now dispatches up to 245 turn jobs together. Every history still reduces in the original card order. Wider trees retain the per-history fallback.
- The batched river kernel clears blocked rows and overwrites every other row. It packs pairs of reach values into SIMD lanes while keeping each lane's summation order. In alternating WASM blocks with matching strategies, the experimental kernel reduced 64-hand reference training time by 2.9% across the two paired runs and 128-hand training by 1.6% in one pair. Those timings exclude qualification and do not predict whole-workflow speedups.

The production worker at `adf48df45` took 7.400 s at 64 hands and 33.011 s at 128 in one run each. The original 64-hand trial already met ten seconds. The small timing sample and machine load limit comparisons. Both original strategies and the 64-hand expanded strategy retained their exact keys.

The main change at 128 hands was avoiding a slower fallback. With the original strategy resident, the seeded expanded solve would have needed a projected 2,008,451,467 bytes, exceeding the 2,000,000,000-byte budget. The old worker chose ordinary weighted DCFR and took 256 reference updates. The new worker fits the seeded solver and takes 140. Its expanded strategy has a different key. The old reference achieved 0.42208% and the new one 0.46927%, both within tolerance. Comparisons of the original strategy across those references also depend on how each responds to newly available actions.

| Hands per seat | Projected combined peak, old → new | Measured allocator peak, old → new | New peak WASM memory |
| --- | ---: | ---: | ---: |
| 64 | 1,154.49 → 997.55 MB | 895.12 → 738.18 MB | 866.12 MB |
| 128 | 1,988.95 → 1,688.38 MB | 1,733.21 → 1,426.81 MB | 1,703.22 MB |

Values use decimal MB. The old 128-hand projection in the table is for the fallback that actually ran. The projections include the retained policy and scratch and navigation allowances. Allocator and WASM peaks are the largest reported through activation. WASM linear memory can remain above the live allocations. None of these counts measures the entire Chrome process.

With an explicit 800 MB limit, the 64-hand original solve qualified, the worker refused the audit during preflight, and navigation after a check kept the original strategy key. A separate development-server test used the UI's 2 GiB option. It reproduced the 64-hand strategy keys, retained the check-check line during activation and restored the original key on undo. Keyboard reactivation, desktop layout and a 390 × 844 mobile viewport were checked separately from timing.

## Reproduce

1. Regenerate both packages with `npm run build:postflop-core:threaded`, run `npm run build` and serve the production worker and its assets on the same origin with COOP and COEP. Use a visible foreground document with `crossOriginIsolated` enabled. The recorded run used loopback assets with `Cache-Control: no-store` in isolated headless Chrome.
2. Evaluate the output of `node scripts/postflop/expansion-browser-source.mjs` followed by [the benchmark runner](../../scripts/postflop/refinement-benchmark.js). Set `workerUrl` to the emitted postflop worker chunk. Use a separate call for each width with a 70-second pause before each series.

   ```js
   await postflopRefinementBenchmark({
     workerUrl, ids: ['flop-100bb-64'], repeats: 3, limitMs: 120_000,
     memoryBudgetBytes: 2_000_000_000,
   })
   // Save globalThis.postflopRefinementReport before repeating with flop-100bb-128.
   ```

3. Run `node --test scripts/postflop/*.test.mjs` to verify the archived trials. For a native replay of both original and both expanded policies, build the release `river` binary with `--features allocation-tracking,parallel` and run `POSTFLOP_WIDE_REFINEMENT_REPLAY=1 node --test scripts/postflop/wide-refinement-receipt.test.mjs`.
