# River sizes in deep turn studies

**Keep the public menus unchanged.** Adding a 33% river bet was useful on some
boards. No single restoration reliably met the additional NashConv limits of
2% of starting pot for Quick and 0.5% for Standard. Keep Custom for studies
where a missing size matters. The next test should examine the continuation
chosen after the first omitted wager on individual hands.

## Setup

The [study runner](../../scripts/postflop/river-size-study.mjs) crosses the
turn pot raise with three individual river restorations for both seats. Each
row below is additional NashConv in percentage points of starting pot, on
the same larger action tree for that board, after qualifying at Standard.
Root has shove-only raises. Raise also allows a pot raise on the turn. Each
base permits a 75% river open or shove. Each addition starts over from that base.

| Turn | Menu | Base | +33% bet | +125% bet | +pot raise |
| --- | --- | ---: | ---: | ---: | ---: |
| Ah Jh 7h 2d | Root | 7.170 | 3.919 | 7.108 | 7.173 |
| Ah Jh 7h 2d | Raise | 6.852 | 8.376 | 6.926 | 6.927 |
| As Js 6s 2c | Root | 1.711 | 0.004 | 0.216 | 0.117 |
| As Js 6s 2c | Raise | 2.671 | 3.182 | 0.172 | 3.420 |
| Qc Jc 9h 3c | Root | 0.352 | 1.722 | 0.124 | 0.012 |
| Qc Jc 9h 3c | Raise | 0.135 | 0.101 | 0.089 | 0.016 |
| Jd Td 6h 5d | Root | 20.841 | 17.154 | 20.311 | 16.622 |
| Jd Td 6h 5d | Raise | 2.244 | 0.384 | 2.778 | 2.323 |

The first board repeats the December 13 weighted 195bb case. The other three
boards were set before measurement, with 195bb, 120bb and 150bb behind.
The last two also change the range weights. Each player has three exact
holdings with blockers. All public river cards are included. The common tree
now also permits a 125% river bet, so its numbers differ from December 13.

## Interpretation

The independent evaluator freezes shared strategy rows. After an omitted
action it follows the fixed common control. An attack on the frozen base
and an evaluation after solving the enlarged menu answer different questions.
On the first board the isolated 33% attack on Raise added 6.17% at Standard.
Re-solving with 33% available still left 8.38% from other deviations on the
common tree. The raw data includes the check/call sensitivity extension, both
seats' gains and a ranking by reduction in total common-tree NashConv.

At Quick the first board's Root plus 33% reached 1.524% extra, inside the
2% screen. It missed Standard. On the diamonds board the Raise plus 33%
result moved from 0.384% at Standard to 0.794% at a fixed 2,048 updates.
The spades board moved from 2.671% to 0.026% for unmodified Raise. Both
the candidate and the off-menu control can change with the training budget.
A 512-update common control failed on the reference board. All eight
comparisons for that board at that checkpoint remain unverified. The
2,048-update follow-up retained every original case and failure.

On the reference board with fixed 2,048 updates, Root took 315 ms and
651,772 peak incremental allocator bytes. Adding the 33% river bet took
668 ms and 986,556 bytes. The 125% bet took 487 ms at the same peak.
The river raise took 543 ms and 819,236 bytes. These are single native
measurements excluding the response audit. No browser speed or unrestricted
equilibrium conclusion follows.

## Reproduce

Run in the repository root, serially. The [summary](../../data/postflop/river-sizes-2026-12-14.json)
and [compressed raw cases](../../data/postflop/river-sizes-2026-12-14.raw.json.gz)
include both stopping rules, both fixed caps, exact inputs and outcomes.

```sh
D=$(mktemp -d)
POSTFLOP_MENU_OUTPUT="$D" node_modules/.bin/vitest run lib/postflop/menu-audit.test.ts
cargo build --release --locked --features allocation-tracking --manifest-path postflop-core/Cargo.toml --example betting_menu_audit
node scripts/postflop/river-size-study.mjs "$D"
cargo test --release --locked --features allocation-tracking --manifest-path postflop-core/Cargo.toml --example betting_menu_audit
node --test scripts/postflop/river-size-study.test.mjs
```
