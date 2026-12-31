# Reusing a verified menu after the expanded-tree audit

December 30, 2026 · [Browser trials and fixtures](../../data/postflop/verified-refinement-2026-12-30.json.gz) · [Original single-size study](expanded-tree-2026-12-30.md) · [Audit contract](postflop-core-contract.md#expanded-tree-response-audit)

## Using the feature

1. Choose **Standard** and solve the study. Custom remains the default menu.
2. Select **Run expanded-tree audit**. The before and after measurements refer to the start of the study. They use the same expanded game and the same frozen reference policy.
3. If the audit offers **Use verified menu**, review the added sizes and the resulting expanded NashConv. Accepting loads the already solved strategy. The separate single-size option still starts a fresh solve.
4. **Undo last menu change** removes the whole group. The worker keeps both strategies for immediate undo and restores as much of the current line as the destination game allows. A new audit releases the spare strategy. Custom inputs stay intact.

## Browser measurements

All ten final trials passed the 0.5% **total** expanded NashConv target. Times below are medians of five fresh workers per fixture. Audit through activation starts at delivery of the initial solve. End to end starts immediately before worker creation. Both stop at delivery of the activated root strategy.

| Study | Expanded NashConv before → after | Initial solve | Audit through activation | Activation alone | End to end | End-to-end range |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 100bb flop, 32 × 32 | 3.0688% → 0.4971% | 2.975 s | 4.938 s | 0.53 ms | 7.912 s | 7.246–8.992 s |
| Broad river, 440 × 482 | 1.5883% → 0.4747% | 0.028 s | 0.269 s | 1.40 ms | 0.306 s | 0.256–0.350 s |

The flop audit through activation took 4.784–5.663 seconds. All sampled navigation round trips after activation took less than 1 ms. The peak WASM memory sizes through activation were 484,376,576 bytes on the flop and 4,128,768 bytes on the river. These figures exclude browser overhead. Combined solver estimates were about 735 MB and 99 MB, respectively, within the 2,000,000,000-byte budget.

Measurements used a foreground isolated headless Chrome 159 tab, an Apple M5 with 10 CPU cores and 16 GiB, and production Webpack assets served over loopback with no-store headers. The worker used ten compute lanes for the flop and one for the river. Trials ran serially with alternating fixture order. Timings exclude user input, rendering and the separately measured navigation requests. The browser process was reused. A fresh worker does not imply a cold browser or a remote network fetch.

### Flop

The 2bb starting pot, 100bb stacks, 1bb ordinary bets, shoves, zero-raise cap, 32 hands per seat, future cards and later grids match the original fixture. Only 150% pot produced a distinct legal additional opening size. The earlier workflow added it for the out-of-position player and independently solved and re-audited that 449,936-node game. Its median across all four stages was 30.41 seconds. The new workflow activates the 561,218-node reference with the 150% option for **both** players. Its exact best-response check already measures that entire game. The workflow and resulting menus differ.

The worker now admits eligible medium flops to the existing showdown-equity seeded schedule. Both seats must have 32–63 live combos, with at least eight million projected action cells. The [remaining conditions and fallbacks](postflop-core-contract.md) still apply. The narrower river path keeps double precision. Exact checks at 160 updates missed the target, then the base qualified at 184 and the reference at 176. The reference game matches the original study, though the training schedule changed the strategy. Compare before and after within each trial.

The archive also includes an earlier pilot. With the wider schedule’s checkpoint spacing the base qualified at 192 and the reference at 180. Three of five complete runs exceeded ten seconds, with a 10.298 s median. The final rule uses the square root of the observed gap ratio to schedule the next exact check. It saved 12 updates. Host load varied between series, so the timing difference cannot be attributed to the checkpoint change alone.

### River

All four individual additions worsened the 20bb-pot river. The worker then tested a group for both players, adding 50% and 150% bets alongside 75% and a 50% raise measured from the pot after calling. The original all-in option remains. That 63-node game qualified at 128 updates with **0.4001%** in-game NashConv. The expanded comparison against the original 123-node, 160-update reference measured **0.4747%**. The reference strategy key matches the earlier study. The worker keeps the first qualifying group, with up to four groups considered. There is no claim of minimality.

These checks cover the configured games and specific expanded menus. The reference supplies the defense after an omitted action. Extra sizes on later streets, unrestricted no-limit betting, different ranges and other devices can produce different results. Passing an added-gain screen alone does not establish a total NashConv bound.

## Reproduce

Build with `npm run build`. Serve the production assets with cross-origin isolation and locate the dedicated Solver worker URL in this build. Load the output of `node scripts/postflop/expansion-browser-source.mjs` and then `scripts/postflop/refinement-benchmark.js` in the same foreground page. Supply the actual asset URL as `workerUrl`.

```js
await postflopRefinementBenchmark({ workerUrl, repeats: 5, cacheState: 'fresh workers' })
globalThis.postflopRefinementReport
```

The archive records relative asset paths, source and binary hashes, inputs, both policy identities, trial scores, activation and navigation. Run `node --test scripts/postflop/*.test.mjs` to check the archived results. For a fresh independent scalar replay of the two comparisons run `POSTFLOP_REFINEMENT_REPLAY=1 node --test scripts/postflop/refinement-receipt.test.mjs`. Native release replays also reproduced all five distinct browser game keys, strategy keys and NashConv values.
