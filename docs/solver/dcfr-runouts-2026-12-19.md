# Dense flop traversal and all-in runouts

On the Ac Jd 7h test with 32 hands per player, all six fresh Chrome workers
returned a qualified strategy in **4.21 to 4.43 seconds**. Median delivery
time fell from 5.85 to 4.33 seconds in this session, a 26% reduction.
Keyboard submission through the first usable result took 4.48 seconds in a
separate app run. The first Check view and its repeat each took at most
0.22 ms in the worker benchmark, excluding rendering.

[Raw measurements](../../data/postflop/dcfr-runouts-2026-12-19.json) use
the [previous fixtures](../../data/postflop/batched-showdowns-2026-12-18.json).
Each hand is one weighted private combination. Both players have 100 BB behind
a 2 BB starting pot. The configured betting tree includes a 1 BB bet and an
all-in on each street, with no raises. The solver enumerates all compatible
private deals and future public cards. The Standard gate requires the sum of
both players' best-response gains to be at most 0.01 BB, or 0.5% of the pot.

| Board | Hands per side | Build or schedule | Updates | Runs | Median | NashConv / pot |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| Ac Jd 7h | 32 | Previous build | 320 | 3 | 5.85 s | 0.4875% |
| Ac Jd 7h | 32 | Fused traversal only | 320 | 3 | 5.51 s | 0.4875% |
| Ac Jd 7h | 32 | New schedule and runout tables | 272 | 6 | 4.33 s | 0.4736% |
| Jd Jh 3c | 32 | New schedule and runout tables | 272 | 1 | 4.13 s | 0.4525% |
| Kc Jc 7c | 32 | New schedule and runout tables | 224 | 1 | 3.35 s | 0.4584% |
| Ac Jd 7h | 16 | New schedule and runout tables | 320 | 2 | 4.14 s | 0.4933% |

The primary result has NashConv 0.00947239 BB and exploitability
0.00473619 BB, half of NashConv. The tree contains the same 9,549,568
combo-action cells. The bound applies to the configured betting game.
Larger trees, other ranges, other machines and extra bet sizes need separate
measurements. The prior build's [earlier median](batched-showdowns-2026-12-18.md)
was 9.63 seconds on the same machine. The table uses a fresh baseline because
load and thermal conditions can substantially affect wall time.

## Where the time went

- A river with one or two opening wagers, check and final fold/call responses
  can use a direct traversal. It avoids constructing a bettor's reach on lines
  where only the other player acts again. The threaded kernel normalizes two-
  and three-action opponent rows and discounts them from a single read. These
  changes alone preserved the entire previous snapshot. More complicated
  betting structures use the general traversal.
- After an all-in call there are no decisions to update. For each compatible
  private pair the solver counts loss, tie and win outcomes over the 45 × 44
  ordered flop runouts or 44 remaining rivers. It converts counts to average
  chip payouts for each seat, including odd chips. Each training pass can
  then multiply these tables by the current opposing reach. Qualification
  and navigation still use the ordinary exact card traversal.
- A [separate training schedule](postflop-core-contract.md#m4-joint-flopturnriver-extension)
  discounts positive regret more strongly early and retains it longer later.
  It also checks sooner when approaching the target. The primary game's
  256-update average missed at 0.01044222 BB and the 272-update average
  passed. The tables change the order of floating-point additions. The new
  schedule has its own strategy identity and both earlier recipes remain
  available for replay.

Median training time was 5.29 seconds on the baseline, 4.99 seconds with
the traversal changes alone and 3.75 seconds on the final build. The latter
comparison combines the new schedule, tables and checkpoint timing. It
does not isolate the contribution of each change.

## Memory and verification

The 32-hand allocation peak increased from 190,558,232 to 191,717,310 bytes.
The conservative ten-lane estimate increased from 356,197,632 to 357,713,886
bytes, within the 512 MiB budget. With the budget set to the original
356,197,632 bytes, the browser kept ten lanes and replayed the previous
weighted schedule in 5.41 seconds. It returned the original snapshot exactly.

All four final browser snapshots and the original weighted control matched
parallel native replay, including strategy keys and best responses. Native
tests compare river traversal against the general path bit for bit and
compare all-in tables with a recursive chance walk. An additional scalar
browser check qualified all five prior river fixtures. The UI check exercised
keyboard submission, Check and Undo at desktop and mobile widths.

## Reproduction

Use the [browser harness instructions](dense-flop-2026-12-17.md#reproduction)
and the fixture names in the raw measurements. The reference machine was
an Apple M5 with ten cores and 16 GiB RAM, running isolated headless Chrome
159 against the local development server with shared memory and ten compute
lanes. Run one foreground worker at a time, using navigation, a 536870912-byte
budget and targetPotFraction 0.005. The main result combines two groups of
three fresh workers with the same game key and strategy key. Use revision
`d2fbd9e6a` for the previous build.

For native replay, run the release `river` binary with features
`allocation-tracking,parallel` and `RAYON_NUM_THREADS=9`. Supply the recorded
game, iteration count and `trainingSchedule` of `wide-flop-runout` for the
new snapshots or `wide-flop` for the control. The native checkpoint series
in the raw file reports NashConv in BB.
