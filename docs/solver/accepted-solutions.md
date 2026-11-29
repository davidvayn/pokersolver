# Accepted saved-study ledger

Catalog snapshot: 2026-11-29. This consolidates the dated library-expansion
reports; it does not claim a fresh native solve, browser acceptance run or
full-game equilibrium certificate.

## Scope and source of truth

There are **37 studies: 29 flops, four turns and four rivers**.
Their serving files total 2,260,001,454 uncompressed bytes in
74,871 files, including manifests and binary shards. A browser loads only
the selected study and needed shards, not the entire corpus.

- [River/turn catalog](../../data/solved-spots/catalog.json) and
  [flop catalog](../../data/solved-spots/flop-catalog.json) retain full-precision
  verification summaries, byte counts and exact immutable SHA-256 identities.
- [Source definitions](../../data/solved-spots/) retain declared ranges, weights,
  boards, pot/stacks, action grids, iteration budgets and registry membership.
- Each study link below names its exact content-addressed JSON artifact or
  manifest; its filename preserves the complete accepted SHA-256.
- These are rake-free conditional games with illustrative starting ranges, not
  certified preflop-derived ranges or newly accepted 50bb/100bb full-hand models.

## Unchanged acceptance contract

Every entry records acceptance under **summed unilateral best-response gain
(NashConv) <=0.05bb per starting spot** and **maximum available action-EV
discrepancy <=0.0001bb**. Do not halve NashConv to clear that gate. Probability
and payoff-conservation checks also remain mandatory.

The artifact verifier evaluates the frozen representation users receive.
An independent native checker integrates hidden opponent hands before
maximizing; TypeScript checks add an independent rules/evaluator path and
exhaustive public-branch checks on the saved fixtures. These are numerical
checks of finite conditional games, not formal proof of the whole application.
Zero Monte Carlo SE is not zero numeric error or a zero strategy gap.
Zero-compatible-opponent-reach rows have unavailable EVs, not invented values.

Original claims and methods are preserved in the catalogs/artifacts and
[playback contract](solved-spot-library.md). The new solver's pot-relative
target does not replace these existing absolute gates.

## Accepted identities and measured values

Values below are rounded for reading. Catalog/artifact values remain authoritative.
Combo counts are the board-legal starting support in BTN/BB order.

| Study and immutable artifact | Pot (bb) | BTN/BB combos | NashConv (bb/spot) | Max available EV error (bb) |
| --- | ---: | --- | ---: | ---: |
| [river-50bb-paired](../../public/models/solved-spots/river-50bb-paired/8823f13de847f54cb1c7f9f03c1e3cafd90c216162e74b199acf341033e00292.json) | 12 | 71/63 | 0.000172020 | 1.890e-6 |
| [river-50bb-dry](../../public/models/solved-spots/river-50bb-dry/8a388dc9f462000b7c9eb109b1e840aae86dbf7ce20d81c2bd3ff19da32e88af.json) | 12 | 61/55 | 0.000293954 | 2.001e-6 |
| [river-50bb-three-flush](../../public/models/solved-spots/river-50bb-three-flush/07b8939d8e4ed747e1639b10f537e1416608e9c8c1fe1550edefd8937f355815.json) | 12 | 71/69 | 0.000100904 | 2.307e-6 |
| [river-100bb-connected](../../public/models/solved-spots/river-100bb-connected/3f7bd6925858bb9bf4f11cbf86013280ed34d0334faf2b136a1d36b91c280c93.json) | 20 | 69/60 | 0.000037370 | 4.049e-6 |
| [turn-50bb-draws](../../public/models/solved-spots/turn-50bb-draws/0f1a25bf2de1c4adcd471cfe6a4a084a17b386bbaa97542808e2c5fbafa91807.json) | 32 | 14/14 | 0.008133890 | 3.294e-6 |
| [turn-50bb-broader](../../public/models/solved-spots/turn-50bb-broader/ca38bba6455117c9c8ef6e4850b6453a18a5329390e7d8fa818d88c02b77d787.json) | 32 | 30/27 | 0.006253188 | 2.676e-6 |
| [turn-100bb-dry](../../public/models/solved-spots/turn-100bb-dry/7878b4c609dec799c79324decee0ca4d29b50116b6b9b9efd3cf7280282c7e13.json) | 60 | 33/26 | 0.006901902 | 6.395e-6 |
| [turn-50bb-weighted](../../public/models/solved-spots/turn-50bb-weighted/8f0773fcd61a486fadd5d86ec0bad3cead11b74c8aaa4f42966e62461ad462cf.json) | 32 | 30/27 | 0.005083669 | 2.589e-6 |
| [flop-50bb-draws](../../public/models/solved-spots/flop-50bb-draws/dda53afb0ca6af19e6be7dc17b6aad8dc4d41ac60203856914c361f688617c50.json) | 32 | 7/7 | 0.006275099 | 1.907e-6 |
| [flop-50bb-broader](../../public/models/solved-spots/flop-50bb-broader/97bd42530d7c1073e4ece106feaa2eb0a918f547be5130823387dc44a292c2c9.json) | 32 | 19/16 | 0.004005255 | 1.907e-6 |
| [flop-100bb-dry](../../public/models/solved-spots/flop-100bb-dry/1588f03f14ac267e83c9d36245ffb68a555330afbf92fbec4ab00bdcbe2437dc.json) | 60 | 14/13 | 0.028443979 | 3.815e-6 |
| [flop-50bb-paired](../../public/models/solved-spots/flop-50bb-paired/e32f3cfd5c6f695de1116e730414782f2f6bcd56ed3b90d5618260a76e686eea.json) | 32 | 12/15 | 0.004514384 | 1.907e-6 |
| [flop-50bb-monotone](../../public/models/solved-spots/flop-50bb-monotone/482b1c96499acc38981eff347b9e21980261be06467b5903185c51fdafcf3cfb.json) | 32 | 20/17 | 0.004376828 | 1.907e-6 |
| [flop-100bb-connected](../../public/models/solved-spots/flop-100bb-connected/8f93a68de4070b6c4a6fc4502754348a468b00902821e9089fd02d18b587fe22.json) | 60 | 18/19 | 0.008223727 | 3.815e-6 |
| [flop-20bb-low-hearts](../../public/models/solved-spots/flop-20bb-low-hearts/ddfaa7a7a0fabbe3f07506fd2c3351e9f165d57a6978793fd7b040af3ae6d8ea.json) | 6 | 13/10 | 0.004679385 | 9.537e-7 |
| [flop-50bb-deeper](../../public/models/solved-spots/flop-50bb-deeper/f9bd1122f58ce266835bd02bf66e50b987d0b075e94b62c83e532257e2ae881b.json) | 12 | 13/10 | 0.005879573 | 1.907e-6 |
| [flop-100bb-deeper](../../public/models/solved-spots/flop-100bb-deeper/3c5ffd6fc98d380d030fc8e0ee7fa24dd2f74c612def6952602e80818d22ea3f.json) | 24 | 13/10 | 0.014057855 | 3.815e-6 |
| [flop-20bb-ace-high](../../public/models/solved-spots/flop-20bb-ace-high/f0c96617cb999f7fcc17dcf82beb92bcc4b789cde3e2f87bcae2ef10ba008781.json) | 12 | 24/23 | 0.049097823 | 9.537e-7 |
| [flop-100bb-low-paired](../../public/models/solved-spots/flop-100bb-low-paired/20583af52c709afaeffc9e48d101ffb5a7b8faf6686f390f52f92e8dd7fe2cc3.json) | 60 | 27/21 | 0.022200227 | 3.815e-6 |
| [flop-20bb-monotone](../../public/models/solved-spots/flop-20bb-monotone/608a4bd92fdbe1b7ca6f9fe5253834014e13e298cd82b69f6f315599d3e6ce18.json) | 12 | 27/27 | 0.029390614 | 9.537e-7 |
| [flop-50bb-two-tone](../../public/models/solved-spots/flop-50bb-two-tone/fd6ae70fbc0c4567e77c2e9b2d3f24c391c1c738e860012ec4a8accc1b5eeccc.json) | 32 | 32/30 | 0.017273276 | 1.907e-6 |
| [flop-20bb-queen-paired](../../public/models/solved-spots/flop-20bb-queen-paired/ec9a61ab4436012e4544a6659d06bbd42e70c7608b6897881fb212e3884bf000.json) | 12 | 31/29 | 0.033285290 | 9.537e-7 |
| [flop-100bb-monotone](../../public/models/solved-spots/flop-100bb-monotone/6240516fb508d193396e48268505008a0979566e65e8486060ba0edc7d519e0c.json) | 60 | 30/27 | 0.012385700 | 3.815e-6 |
| [flop-20bb-connected](../../public/models/solved-spots/flop-20bb-connected/7e45d9da54dcba08ed9a0a3e433cde960f2a580115e0ccec4b5f8f360a504434.json) | 12 | 32/29 | 0.027641656 | 9.537e-7 |
| [flop-100bb-paired-aces](../../public/models/solved-spots/flop-100bb-paired-aces/dce6edd067c8ad89ed1eb54a6caa90190d720be1ce0b41460e188467ae3ab4e2.json) | 60 | 29/29 | 0.019546626 | 3.815e-6 |
| [flop-20bb-broadway](../../public/models/solved-spots/flop-20bb-broadway/20df2f73987de041cb0fbe54eef88577affcc6ae1e531b31985f196ab3ec7337.json) | 12 | 30/30 | 0.007426212 | 9.537e-7 |
| [flop-50bb-low-rainbow](../../public/models/solved-spots/flop-50bb-low-rainbow/b20c02ce5586891027842d942f8b3fcff1f2ba1bf3befea1bad285eeef0a9b0e.json) | 32 | 31/31 | 0.025807488 | 1.907e-6 |
| [flop-50bb-trips-nines](../../public/models/solved-spots/flop-50bb-trips-nines/a92c3cc7d39e7926471f130727cc16fb301f0bb159a4927200e0db3a49d2b40a.json) | 32 | 30/30 | 0.026448648 | 1.907e-6 |
| [flop-100bb-wheel-clubs](../../public/models/solved-spots/flop-100bb-wheel-clubs/daddf929bba637b3d62b9189c7071435be620c9442f869ff06ee04b11e16e102.json) | 60 | 32/31 | 0.026515841 | 3.815e-6 |
| [flop-20bb-paired-fives](../../public/models/solved-spots/flop-20bb-paired-fives/b20cf7c5d37bfc0305f3547b896acf49e729653d43d4cc63e57ed0ed624a3ec9.json) | 12 | 32/30 | 0.017393003 | 9.537e-7 |
| [flop-100bb-broadway-clubs](../../public/models/solved-spots/flop-100bb-broadway-clubs/52024e01da9d9d0c79f8da4ed59a0d9f255836fbe5b99f4b4627b1b36cd1009b.json) | 60 | 32/30 | 0.038429565 | 3.815e-6 |
| [flop-50bb-king-rainbow](../../public/models/solved-spots/flop-50bb-king-rainbow/e43184db6ecd7aa259111e0da880b8de16fdfa86d7afbe166d809fab6ad4b844.json) | 32 | 32/31 | 0.033786445 | 1.907e-6 |
| [flop-100bb-paired-eights-clubs](../../public/models/solved-spots/flop-100bb-paired-eights-clubs/0d0104ace6c0a311892d81f4f5c2f9ef1bea5e8938a7f1c5c6c2573a65ff8b9e.json) | 60 | 32/32 | 0.030792969 | 3.815e-6 |
| [flop-20bb-jack-high-clubs](../../public/models/solved-spots/flop-20bb-jack-high-clubs/3a09846839c158f67da635d5b30ccc3fd7e38ad7c61ce73a5b9c4c2b29a3bef0.json) | 12 | 31/32 | 0.006386016 | 9.537e-7 |
| [flop-50bb-queen-diamonds](../../public/models/solved-spots/flop-50bb-queen-diamonds/4154b7f87f25d28f0003adaa87c79001a130f7872788eb947f9298b58d308d02.json) | 32 | 32/32 | 0.015002104 | 1.907e-6 |
| [flop-20bb-eight-rainbow](../../public/models/solved-spots/flop-20bb-eight-rainbow/487ce1f2517ac6571b3dcd4df6140057e71c29acfe79097d23ba8ef3aba2f4ec.json) | 12 | 32/32 | 0.011831596 | 9.537e-7 |
| [flop-100bb-trips-queens](../../public/models/solved-spots/flop-100bb-trips-queens/86d812eeaa8ab7b009209386ccad617c530c92e26542226dcf232628341a0bed.json) | 60 | 32/32 | 0.023296563 | 3.815e-6 |

## Verification and historical acceptance evidence

The compact commands and failure behavior are in
[the saved-study contract](solved-spot-library.md); binary layout and retry
semantics are in [the flop format](flop-shards.md).

Dated expansion reports at pre-cleanup commit `10cf425d9` record their original
native acceptance/re-import, independent TypeScript checks, build checks and
browser acceptance outcomes. The latest, for example, is recoverable with:

```bash
git show 10cf425d9:docs/solver/eight-rainbow-and-trip-queens-2026-11-22.md
```

That report's source budgets were 256 updates for the eight-high study and
512 for trip queens after the 256-update export was rejected. Neither source
nor accepted output was changed during consolidation. Historical UI reports
include both-seat complete hands, hidden-card reveal, retry without double
grading, keyboard review, viewport/theme/motion checks and the known favicon
404. They describe those dated runs, not a new browser test of today's tree.

During this documentation cleanup, catalog-listed JSON artifact/manifest byte
counts and SHA-256 values were checked directly and the serving-size total was
recomputed from manifest descriptors. No solver was rerun and binary-shard
contents were not re-audited.
