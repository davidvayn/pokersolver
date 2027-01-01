# Live postflop practice

## Start a hand

Use [From preflop](deep-heads-up.md) to generate a weighted 100 or 200 BB spot with an optional opponent read. Both tabs default to **Adaptive + raises** for these spots. Open **Betting tree** to see the sizes or choose **Compact** for the original raise-free menu. Both keep every unblocked combo with positive chart weight. The solver checks both players' best responses against all selected actions, including the extra flop bets and legal raises in the expanded game.

- In **Practice → Live solver**, choose a flop, turn or river. **Customize spot** lets you edit the board, starting pot, stacks and weighted ranges. Choose a solve quality and press **Solve spot**. The default is Standard, with a 0.5% NashConv target and a 1 GiB working-memory budget.
- In **Solver → Postflop study**, use **Solve and play** for a new game or **Play this spot** at any reachable decision. The latter uses the active strategy, including an activated adaptive menu, and conditions the deal on the line so far. The study's quality setting carries through. Solver starts at Standard (0.5%). Both tabs keep a tighter target if selected. Imports use 4 GB for expanded single-raised games and 2 GiB for the other chart games. A large study can leave insufficient memory for the optional decision replay.
- Choose OOP or IP. If you act first, you can pick a specific combo with positive support or have the worker deal from the current range. When the opponent acts first, a supported exact hand from the deep setup can still be pinned. Otherwise the worker draws both hands. **Next hand** reuses the solve and your seat and card settings.
- In Solver, **Back to study** returns to the starting decision. **Review played line in Solver** opens the exact completed action and card history for further inspection. Either choice keeps the qualified strategy and retains any available menu undo.

Only modeled actions are available. At a zero-reach study node there is no conditional public deal to sample. Return to a reachable decision to start a hand. Choose a new configuration in Solver to study other bet sizes. Each spot is a conditional heads-up postflop game without rake. Live hands stay in memory and do not enter full-hand Practice history or Stats.

## Read the feedback

Each choice records the board, the actions available at that moment, the solver's frequencies for your two cards and their conditional continuation values. **EV gap from best** is the largest modeled action EV minus your chosen action EV. The solver evaluates each alternative against the range you face, assuming both players follow the frozen strategy afterward. A mixed action can have a small gap. A root NashConv bound does not guarantee equal precision for every hand on an infrequent line.

EV and settled results use BB relative to stacks behind at the original study root. Winning a 6 BB starting pot without investing more means +6 BB for the winner and 0 BB for the other player. The two results sum to the starting pot. A fold returns unmatched chips. At showdown the worker uses the actual dealt cards and the portable Rust payout rules. The realized result of one hand does not determine the EV gap.

**Review a decision** changes the historical board and action table. **Current ranges** always shows the current public line. The OOP and IP views show both public marginal distributions. **Opponent vs. you** also removes hands blocked by your own two cards. All three use the observed actions and the solved players' frequencies. The actual opponent combo is hidden until showdown and stays hidden after a fold.

## Implementation and checks

[LivePlay](../../lib/postflop/live-play.ts) starts from the worker's existing frozen views. The [range tracker](../../lib/postflop/live-ranges.ts) multiplies each acting combo's reach by its action probability and removes combos blocked by new cards. It normalizes each public marginal after multiplying by the other seat's compatible mass. A random deal samples OOP from this marginal, then IP conditional on the drawn OOP cards. Drawing two independent hands and repeatedly redrawing only conflicts would generally give the wrong joint distribution.

The opponent samples from its own frozen row. Future board cards are uniform among cards left after removing both hands and the board. Public chance weights already average over private holdings and would be incorrect for a fixed deal. Private cards are drawn once. A zero-frequency user decision can eliminate the public posterior while a hero-conditioned opponent distribution and counterfactual EVs still exist. Missing conditional values stay unavailable.

The [client](../../lib/postflop/client.ts) checks the job, request, game and strategy identities. [Frame validation](../../lib/postflop/live-validation.ts) checks action menus against the current street pot, chip accounting, card blockers, normalized ranges, hand visibility and feedback continuity. Ending a hand invalidates pending replies. Editing a game or leaving a workspace releases its worker. Playing from a study uses a separate cursor, so hiding the cards never requires a new solve.

Run the focused checks with `npm test -- lib/postflop/live lib/postflop/session.test.ts components/solver/Live components/practice/Live`. The [WASM integration suite](../../lib/postflop/live-play.integration.test.ts) independently enumerates weighted deals to check posteriors, compares action values to exact frozen rows, and covers subpaths, changed pots, folds, all-ins and showdown.

In isolated Chrome, the four Practice examples qualified at Standard and completed hands. The production worker also reproduced the [64- and 128-hand adaptive study](adaptive-refinement-2026-12-30.md) strategies. With the 2 GiB setting, the verification played the extra 3 BB opening on the 2 BB flop, opened the completed line and restored the original strategy key via menu undo. These are functional checks on two known games. See the adaptive study for the separately timed trials.
