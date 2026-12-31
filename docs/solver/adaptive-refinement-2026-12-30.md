# Adaptive flop sizing and selective warm starts

December 30, 2026 · [Raw browser trials and inputs](../../data/postflop/adaptive-refinement-2026-12-30.json.gz) · [Cold reference study](wide-refinement-2026-12-30.md) · [Worker contract](postflop-core-contract.md#expanded-tree-response-audit)

## How to run it

In Solver, start a **Custom** flop with **Standard** quality. Select **2 GiB** of explicit working memory to cover both measured games on a threaded browser. Once the original strategy qualifies, choose **Run adaptive audit**. The panel lists the additions and reports the original strategy's deviation gains against the selected menu. **Use verified menu** activates a qualifying improvement without another solve. **Undo last menu change** restores the original strategy. The ordinary expanded-tree audit remains available separately.

## What the solver verifies

The [100 BB fixtures](../../data/postflop/dcfr-wide-2026-12-19.json) start on A♣ J♦ 7♥ with a 2 BB pot. Each player has 64 or 128 weighted hole-card combinations, a 1 BB bet and an all-in on each street, and zero raises. Both widths yield the same selection. Of 58 seat-specific bet candidates, 30 produce distinct legal additions. Each player gains a 150% pot flop opening, including the in-position opening after a check. This increases the public tree from 338,654 to 561,218 nodes and preserves every legal future deal. The original and expanded game keys match the cold study.

NashConv sums both players' gains from deviating. The limit here is 0.5% of the starting pot, or 0.01 BB. To score the original strategy in the expanded game, its defender follows the new reference after the first omitted action. The score can therefore change when a different reference supplies that defense. The worker offers the reference only if it qualifies in the whole selected game and strictly improves on the original under that same comparison. Its full double-precision best responses determine the final score. The guarantee covers only the included actions. Screened percentages outside the tree have no measured response value.

## Implementation

1. The sizing pass checks 29 pot fractions from 5% to 400% for each eligible seat and action type. Configured wagers, minimum raises, stack depth, pot after calling, chip rounding and gaps in coverage shape the ranking. The pass rejects duplicates and implicit shoves. It adds at most one opening and one raise per seat while respecting the editor limit of three regular sizes per grid. Only the selected additions generate new branches. Later street grids stay fixed.
2. A qualified, eligible seeded base can keep a signed f32 regret copy alongside its frozen averages. The receiving session validates matching roots, weighted ranges and a strict action extension before copying any cells. Shared histories inherit raw average mass and signed regrets by action ID. Added actions start at zero mass and regret. Comparable continuations borrow a prior from the nearest ordinary wager, scaled by half the 0.18 strength, node pot and public chance. The source key and strength enter the versioned strategy identity.
3. For the two new non-shove openings on a fresh, raise-free flop, the first 48 updates train only the branches facing those bets. For each private hand, a temporary choice compares entering the new branch with its exact restricted best response against the frozen defender. A 5% entry floor keeps each hand represented. The in-position opening uses the original check reach. Shared branches stay frozen through these updates. Ordinary full-tree DCFR then resumes. Other shapes use full-tree updates throughout.
4. The first expanded qualification check comes after 112 warm updates below 128 rows or 68 at 128 and above. Missed checks continue training. Every check visits the full game. The expanded comparison assigns chance branches to workers within a 16 MiB scratch allowance, sums in card order and falls back to serial evaluation when needed.

## Browser results

All six trials finished under ten seconds and passed the 0.5% expanded check. Relative to the [earlier cold study](wide-refinement-2026-12-30.md), median time fell 27% at 64 hands and 45% at 128. The timing comparison uses separate runs on the same machine. Native replay reproduced both browser strategy keys and the full quality records.

Production measurements used an Apple M5 with 10 CPU cores and 16 GiB of memory, isolated headless Chrome 159, a foreground document, threaded WASM with 10 compute threads and no-store assets on loopback. Each width ran three consecutive fresh workers after its own 70-second pause, starting with 128 hands. The timer starts before worker creation and stops on receipt of the activated strategy. It includes the original solve, size selection, transfer, expanded training, both quality checks, comparison and activation. Input, rendering, pauses, user decisions and subsequent navigation are outside that time. Each column reports its own median.

| Hands per seat | Original solve | Audit | Activate | Total | Total range | Expanded NashConv before → after | Cold total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 64 | 2.377 s | 2.644 s | 0.57 ms | 5.022 s | 4.565–5.275 s | 0.51300% → 0.48696% | 6.855 s |
| 128 | 4.853 s | 2.897 s | 0.93 ms | 8.050 s | 6.939–8.070 s | 0.52414% → 0.48609% | 14.717 s |

The 64-hand reference used 48 selective updates and 64 full updates. At 128 hands it used 48 selective and 20 full updates. The original solves used 148 and 136 updates respectively. Both returned identical strategy keys and scores across repetitions at their width. The cold reference used 160 and 140 full updates. Compared with those qualified reference scores, the new score improved at 64 hands (previously 0.49937%) and increased at 128 (previously 0.46927%). The training schedule and check times were tuned on these fixtures. Timing and convergence on other games or devices can differ.

| Median audit phase | 64 hands | 128 hands |
| --- | ---: | ---: |
| Preparation including transfer | 227 ms | 342 ms |
| Reference training | 2,189 ms | 2,087 ms |
| Exact qualification | 170 ms | 371 ms |
| Strategy comparison | 51 ms | 110 ms |

| Hands per seat | Combined projection | Allocator peak | WASM linear memory | Slowest navigation |
| --- | ---: | ---: | ---: | ---: |
| 64 | 1,073.95 MB | 814.59 MB | 942.54 MB | 0.68 ms |
| 128 | 1,841.17 MB | 1,579.62 MB | 1,856.05 MB | 1.48 ms |

The explicit worker budget was 2,000,000,000 bytes. The saved regrets add about 76 MB and 153 MB respectively to the cold projection. Memory columns show maxima through activation in decimal MB. Linear memory includes retained capacity. The worker budget excludes browser process overhead. Navigation covers a check, check-check and a turn arrival, including repeated requests.

## Additional controls

- A four-hand spot with a 20 BB pot, 85 BB stacks, pot-sized opening bets, one raise allowed, no shoves and no later bets screened 116 candidates. It selected 25% openings and 50% raises for both players. The expanded strategy used ordinary initialization. Expanded NashConv moved from 18.8502% to 0.34094% of the starting pot. This is a functional check on a small game.
- At 1 GiB on the 64-hand game, the worker discarded the optional seed and reproduced the previous cold reference key and score. With 800,000,000 bytes, it refused the expanded solve and kept the original strategy navigable.
- In a separate development build, keyboard activation, cancellation, check-check line restoration, undo and reactivation matched the recorded 64-hand strategy keys. The desktop and 390 × 844 mobile layouts were checked in isolated Chrome.

## Reproduction

1. Run `npm run build:postflop-core:threaded` and `npm run build`. Serve the production worker and static assets on the same origin with COOP and COEP. Keep the study document in the foreground and confirm `crossOriginIsolated`.
2. Evaluate the output of `node scripts/postflop/expansion-browser-source.mjs` followed by [the browser runner](../../scripts/postflop/refinement-benchmark.js). Set `workerUrl` to the emitted postflop worker chunk. After a 70-second pause, run the following call. Save `globalThis.postflopRefinementReport`, then repeat separately for `flop-100bb-64` after another 70 seconds.

   ```js
   await postflopRefinementBenchmark({
     workerUrl, ids: ['flop-100bb-128'], adaptive: true, repeats: 3,
     limitMs: 120_000, memoryBudgetBytes: 2_000_000_000,
   })
   ```

3. Check the archive with `node --test scripts/postflop/adaptive-receipt.test.mjs`. To reproduce the warmed policies from the original weighted inputs and compare identity and quality, run the native replay.

   ```sh
   cargo build --release --locked --manifest-path postflop-core/Cargo.toml --bin river --features allocation-tracking,parallel
   POSTFLOP_ADAPTIVE_REPLAY=1 node --test scripts/postflop/adaptive-receipt.test.mjs
   ```

## Future live testing

The study worker already owns the qualified strategy, original and expanded game keys, cancellation, activation and navigation. A live exercise can reuse this boundary by passing public action history and weighted ranges and exposing only the acting seat's view. Before connecting Practice, test previously unseen boards, stacks, raise menus, memory limits and actions outside the solved tree. Practice and the existing full-hand study still use their pinned runtime.
