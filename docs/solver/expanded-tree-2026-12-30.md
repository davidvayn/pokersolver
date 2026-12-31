# Testing a small betting tree against extra sizes

December 30, 2026 · [Browser measurements, including fixtures and every trial](../../data/postflop/expanded-tree-2026-12-30.json.gz) · [Core contract](postflop-core-contract.md#expanded-tree-response-audit)

This records the initial single-size workflow. The [verified-menu follow-up](verified-refinement-2026-12-30.md) adds joint river trials and reuses the solved reference on eligible flops and turns.

## How to use the audit

1. Solve the configured game. Custom remains the default. Pick Standard for a 0.5% starting-pot NashConv target.
2. Choose **Run expanded-tree audit**. The worker keeps the original strategy and solves a wider game at the same target. The score covers the whole study from its starting decision even if you have navigated to a later node.
3. Read **Expanded-tree NashConv** for the total gap. **Total added NashConv** isolates how much more the two players can gain by deviating when extra actions are allowed. The added-gain limits are 2% for Quick and 0.5% for Standard. Meeting an added-gain limit alone cannot certify the total gap.
4. Open **Sizes tested** to see each concrete wager and the gain when it is the first new action allowed. The responder can use all expanded continuations after entering that branch. The gains can overlap.
5. **Try this size and solve** adds one size to one seat's grid. On the flop or turn, run the audit again to check whether the change helped. The UI compares scores only when both reference keys match. On the river the worker tests the shortlist first. Reproducing the same trial game and strategy shows its measured result immediately. **Undo last size and solve** removes a single addition. **Remove audited sizes** in Configure game clears them all. Editing the game also clears the additions.

## What changes

The reference can add 5%, 10%, 50% and 150% pot bets and raises of 50% and 100% of the pot after calling. For example, facing 5bb into 20bb, a pot-sized raise goes to 35bb. In a 2bb pot with a 1bb minimum, 5% and 10% bets are illegal. The generator skips duplicate chip targets and avoids introducing a clipped shove at the decisions it tests. It preserves the minimum bet, raise cap, all-in setting, ranges, cards and all later street grids.

The comparison uses the original strategy on shared histories. An omitted action has zero probability until a best response takes it. From that point the defender uses the reference strategy. The exact best responses are conditional on those off-tree choices and on this particular expanded tree. Untested sizes and alternate defenses can change the answer. Exploitability is half of NashConv in this two-player rake-free game.

The full response includes new actions anywhere in the expanded tree. The shortlist considers the opening, the decision after a check, and responses to existing wagers at those decisions, including check-raises. A wager at the starting position can itself be a raise. Only positive gains above one billionth of the starting pot with room in the three-size editor qualify. A size is ranked by its strongest individual deviation. Adding it applies to that player's applicable grid throughout the starting street.

A candidate can help a best responder and still worsen a newly trained strategy. On the river the worker tests up to four distinct sizes sequentially against the same reference, allowing up to 250,000 planned action cells and 512 updates per candidate. A trial must qualify at the requested target. Only a strict improvement in total expanded NashConv can be suggested. This search may miss a better size outside the shortlist. Flop and turn changes are experiments until a second audit verifies them.

The main solve incurs no additional training. For an audit, the worker checks the retained game, view quota, scratch allowance and wider solve against the budget. A river trial also accounts for the live reference. A cancellation is cooperative between WASM calls. A declined audit leaves navigation available and supplies no score. WASM can keep its high-water memory until the worker exits.

## Browser measurements

Headless Chrome 159 on an Apple M5 with 10 CPU cores and 16 GiB. The emitted production worker ran in a foreground, cross-origin-isolated tab. All results use three serial repetitions, alternating fixture order, a 0.5% target and a 2,000,000,000-byte budget except the explicit refusal. Each solve uses a fresh worker through first result delivery. Audit time includes reference training, comparison and any river trials. The benchmark independently re-audits adopted strategies, including river cases where the UI can reuse the trial score. Timings exclude form entry and React rendering.

Times are medians in milliseconds. Gaps are percentages of the starting pot.

| Study | Added size | Solve | Audit | Revised solve | Second audit | Expanded NashConv before → after |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Connected flop, 8 × 8 | OOP 10% bet | 257.9 | 3,460.6 | 482.6 | 3,479.8 | 1.816% → 1.385% |
| 100bb flop, 32 × 32 | OOP 150% bet | 4,628.4 | 7,725.3 | 9,834.1 | 7,713.4 | 2.913% → 0.453% |
| Two-tone turn, 6 × 6 | OOP 50% raise | 22.1 | 183.4 | 23.4 | 179.3 | 2.660% → 0.629% |
| Broad river, 440 × 482 | Keep original | 18.8 | 182.5 | — | — | 1.588% |
| Polarized river, 4 × 2 | OOP 150% bet | 4.4 | 1.7 | 4.2 | 1.3 | 8.744% → 0.444% |
| Facing 5bb, 4 × 2 | OOP 100% raise | 3.5 | 1.6 | 3.9 | 1.1 | 25.319% → 0.436% |

On the two spots still above 0.5% after the first change, we tested a second addition in three further trials. Both chose an IP 50% bet after a check. The connected flop ended at **0.352%** with a 545.5 ms median solve and 146,004 nodes versus 581,484 in the reference. The turn ended at **0.478%** with a 34.2 ms median solve and 4,017 nodes versus 15,801. In each case the starting strategy, expanded game and reference policy reproduced the first revision exactly.

The 32-hand game has 100bb stacks, a 2bb pot, 1bb bets plus all-in on each street and a zero-raise cap. Only the 150% opening was a distinct new legal size. The revised game used 449,936 nodes against 561,218 in the reference. Its three solve times were 8.85, 10.07 and 9.83 seconds. The full four-stage workflow took a median **30.41 seconds**. The audit is an optional cost. These compact flops do not establish full-range performance.

On the broad river, the largest individual deviation was an IP 150% bet. Its re-solve increased expanded NashConv from 1.588% to 3.687%. All four shortlisted changes scored worse, so the app kept the original menu. This is a remaining gap. The effective-stack control had no additional legal wagers, while the 128 MiB flop control fit the baseline but refused a projected 328,491,148-byte audit. Both controls returned an explicit decline in all three runs.

The ordinary-solve control used the production worker at commit `dc7d5969`. The new worker reproduced all 12 original snapshots, including strategy identities and quality fields. Median times in milliseconds moved from 238.6 to 229.1 for the connected flop, 20.4 to 20.7 for the turn, 18.3 to 18.5 for the broad river and 3.2 to 3.8 for the polarized river. Three trials do not establish a latency guarantee.

## Reproduction

1. Run `npm run build:postflop-core:threaded`, `npm run test:postflop-core`, then `npm run build`. The test command includes the native pairwise example and a separate TypeScript reconstruction of the frozen strategies.
2. Run `npm start` and load the solver in an isolated foreground Chrome tab with cross-origin isolation. Find the emitted worker using `rg -l 'wide-flop-selective' .next/static/chunks/*.js`. Use its same-origin URL under `/_next/static/chunks/`.
3. Evaluate the output of `node scripts/postflop/expansion-browser-source.mjs` in that tab. It bundles the production menu helpers and the earlier 100bb flop fixture. Call `await postflopExpansionBenchmark({ workerUrl, repeats: 3, limitMs: 60000 })` and collect `globalThis.postflopExpansionReport`. Run benchmarks serially with builds and tests idle.
4. The ordinary-solve controls use `scripts/postflop/browser-benchmark.js` on the connected flop, two-tone turn, broad river and polarized river with navigation enabled and the same options. For the two follow-up spots, use the first run’s `adaptedGame` as the fixture and repeat the same procedure. The archived report also includes those control results, the build hashes and a relative worker URL. Run `node --test scripts/postflop/*.test.mjs` to verify the evidence.
