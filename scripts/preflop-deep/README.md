# Deep heads-up preflop artifacts

The trainer exports `data/preflop/deep-100.json` and `data/preflop/deep-200.json`. Each artifact contains 169 hand-class action distributions at every modeled decision. Training uses the same private-card representation and evaluator as `postflop-core`.

From the repository root, regenerate both artifacts with:

```sh
cargo run --locked --release --manifest-path scripts/preflop-deep/Cargo.toml -- data/preflop
```

The optional positional arguments after the output directory are boards per sample, DCFR iterations and sampling workers. The default samples 32,768 boards in each of the training and holdout sets, runs 1,600 iterations per depth, and uses four sampling workers. Integer accumulation yields the same chance tallies across worker counts. Use a temporary output directory when inspecting other settings.

## Game and chance model

The players post 0.5 and 1 big blind. The SB can fold or open to 2.5 BB. At each subsequent decision, the options are fold, call, or the next raise to 10, 25, 60 or the effective stack. Only fold and call are available when facing the all-in. The game uses equal starting stacks and zero rake.

The trainer counts compatible exact holdings for each ordered class pairing from the complete 1,326-combo deck. For each board in a seeded uniform river sample with replacement, it evaluates all 1,081 board-legal holdings. Every pair of disjoint holdings contributes to the payoff tally for both seat assignments. The model estimates class-pair continuation payoffs from the compatible board/holding observations and weights the preflop classes by their exact joint deal probabilities.

All-in calls pay signed showdown equity. Other calls play a fixed continuation with no betting until the river, then one bet and a fold or call. The BB acts first. A hand's river strength feature is the midrank percentile of its evaluator score among all 1,081 board-legal holdings, including holdings that share private cards with that hand. The profile uses the player's own holding, the public board and preceding action.

| River decision | Fixed policy |
| --- | --- |
| BB first to act | Bet 75% at or above the 90th percentile and 25% below the 12th percentile. Check otherwise. |
| SB after a BB check | Bet 75% at or above the 82nd percentile and 25% below the 15th percentile. Check otherwise. |
| SB facing a BB bet | Call at or above the 68th percentile. |
| BB facing an SB bet | Call at or above the 58th percentile. |

With pot `P` and stack behind `S`, the river bet is `min(S, P * (0.5 + 1.5 * S / (S + 8 * P)))`. This gives both depths their own continuation values as well as different jam risk. Winning a fold earns the other player's matched preflop investment. A called river bet adds the bet size to the matched stake at showdown.

## What the validation measures

The full preflop tree is traversed with alternating DCFR(1.5, 0, 2). The strategy is averaged with own reach and quadratic iteration weights. At export, weights strictly below 0.001% are rounded to zero and the remaining actions are renormalized within each hand class. This removes residual probability from the early iterations of nearly pure strategies. The artifact records the maximum probability mass removed from any row.

The reported NashConv sums both players' gains from a best response at the modeled preflop information sets. Each responder chooses per own hand class and public history after integrating compatible opponent holdings. The artifact reports this check before and after export rounding on the training payoffs and on a separately seeded holdout sample. It also records blocker-aware reach and conditional action frequencies. The number of mixed classes counts those with at least 1% reach from the acting player's previous actions and at least two action weights at or above 1%.

These are approximate frequencies for the listed preflop sizes and frozen river betting profile. The holdout check measures sensitivity to the sampled boards within that abstraction. Full-game exploitability, accuracy of the river profile and precision of individual frequencies in rare lines are unmeasured.

## Conditional action costs

Each node's `actionLossBb` has one row per hand class in the same action order as `frequencies`. A cost is the best modeled action EV minus the selected action EV, in BB, with the post-cutoff policy used at all subsequent preflop decisions and the original training model used for river payoffs. The conditional EV averages over opponent classes using disjoint deal counts and the opponent's probability of reaching the current node. It excludes the acting player's own prior action probabilities so it can score a hand class outside its baseline range. Every exported row is finite and nonnegative, with a zero for the highest-EV action.

The costs rank marginal deviations from the baseline under the modeled game. Opponent strategy changes can shift those rankings. The Rust tests verify the cutoff and compare action costs to independently evaluated, blocker-weighted matchup rollouts with a nonuniform opponent, including a hand class excluded from the acting player's baseline range.
