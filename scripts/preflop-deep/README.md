# Deep heads-up preflop artifacts

The trainer exports `data/preflop/deep-100.json` and `data/preflop/deep-200.json`. Each artifact contains action distributions and conditional action costs for 169 hand classes at each of the six preflop decisions. The trainer uses the cards and evaluator from `postflop-core`.

Regenerate both artifacts from the repository root:

```sh
cargo run --locked --release --manifest-path scripts/preflop-deep/Cargo.toml -- data/preflop
```

The optional positional arguments after the output directory are complete public runouts per sample, preflop DCFR iterations, workers, final continuation training deals per line and payoff deals per compatible class pair. Defaults are 32,768, 2,400, 8, 3,000,000 and 2,048. Sampling and summation order within a class pair are independent of the worker count. Use a temporary output directory when evaluating other settings.

## Modeled game

The players post 0.5 and 1 BB. The button may fold or open to 2.5 BB. Subsequent decisions allow fold, call, and the next raise to 10, 25, 60 or the effective stack. The all-in response offers fold and call. Stacks are equal and rake is zero. The game computes exact counts of compatible private combos from the complete 1,326-combo deck for each ordered preflop class pairing.

For every depth and non-all-in call line, a separate external-sampling MCCFR policy learns three streets of betting. The BB acts first. Each street offers check or one bet size, then fold, call or one raise, followed by fold or call. The geometric bet targets equal pot fractions across the remaining streets, bounded to 33–150% of the pot and capped by the effective stack. A raise adds half the pot after calling, subject to the minimum full raise and stack. All-in calls settle at showdown. All other showdown stakes include the amounts matched through the last street.

Decisions use position, the complete public betting history, and a private strength bucket computed from the current board prefix. Strength is the evaluator's blocker-adjusted midrank percentile versus board-legal disjoint holdings. Flop and turn also classify private straight and flush draws. The learner retains the current bucket, so distinct board textures and private histories can share a decision. It never uses the opponent's cards or a future street to choose an action. During training the traverser considers all of its legal actions and samples the opponent's policy. The exported continuation payoff integrates every action path of the final averaged policy for the sampled deal.

The pilot draws from the post-call reach factors of the archived [100 BB](../../data/preflop/archive/deep-100-v1.json) and [200 BB](../../data/preflop/archive/deep-200-v1.json) charts and uses one quarter of the final continuation deal budget. Its payoffs produce updated preflop ranges. A final continuation fit uses each seat's normalized mixture of 25% archived and 75% updated range. Both component proposals include 5% uniform combo mass for coverage of off-range hands. This exploration applies only to offline chance sampling for the postflop trainer. The generated preflop ranges come from DCFR and the export cutoff.

## Payoff sampling and validation

For each ordered class pair, payoff sampling rejects board-blocked and overlapping private combos. It samples every compatible class pairing, including hands outside the training proposals' main ranges. Seat assignments share sampled deals. Each class pair has a separate estimate of signed showdown equity with 16 times as many observations as its continuation payoff. This estimate serves as a control variate for the continuation payoff and enforces exact seat symmetry for all-in values.

The training and holdout samples use different seeds and have disjoint complete public runouts up to suit permutation and ordering of the flop's three cards. They can share earlier street prefixes. Only the training sample is used to fit the continuation and update preflop strategies. The holdout sample evaluates the same frozen continuation strategies using independent class-pair deal draws.

The preflop tree is traversed with alternating DCFR(1.5, 0, 2). The strategy is averaged with own reach and quadratic iteration weights. Weights below 0.001% are rounded to zero and the remaining actions are renormalized within each hand class. The artifact records the maximum probability mass removed from any row.

NashConv sums both players' gains from a best response at the modeled preflop information sets. Each responder chooses by own hand class and public history after integrating compatible opponent holdings. The artifact reports NashConv before and after rounding, on training and holdout payoffs. It also evaluates the archived charts against these same payoffs. Reach and conditional frequencies account for disjoint holdings. A class counts as mixed when its acting-player reach is at least 1% and at least two action weights are at or above 1%.

The exported charts produced the following NashConv in BB per hand. The archived chart column evaluates the earlier frequencies on the same learned continuation and holdout payoffs.

| Stack | Training | Holdout before cutoff | Holdout after cutoff | Archived chart on matched holdout |
| --- | ---: | ---: | ---: | ---: |
| 100 BB | 0.000003362 | 0.003811470 | 0.003811395 | 0.200262949 |
| 200 BB | 0.000010670 | 0.005572607 | 0.005572515 | 0.174549633 |

These charts approximate decisions for the listed bet sizes and frozen strength-bucket continuations. The holdout gap measures preflop deviations under that model and reflects payoff sampling error. Full-game exploitability, the strength of the learned postflop policies against unrestricted responders, and the accuracy of individual frequencies in rare lines remain unmeasured.

## Conditional action costs

Each node's `actionLossBb` has one row per hand class in the same action order as `frequencies`. A cost is the best modeled action EV minus the selected action EV, in BB, with the post-cutoff policy at subsequent preflop decisions and training payoffs for the continuations. Conditional EV averages over opponent classes using compatible-deal counts and the opponent's probability of reaching the current node. The acting player's prior action probabilities are excluded, so every class has a usable cost, including classes outside the baseline range.

The tests check the export cutoff, known betting settlements, draw detection, feature isolation across streets, holdout runout separation, exact all-in seat symmetry, and action costs against an independent blocker-weighted traversal with a nonuniform opponent.
