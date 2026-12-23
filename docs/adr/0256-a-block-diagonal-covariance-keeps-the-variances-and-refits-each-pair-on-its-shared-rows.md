---
status: accepted
---

# A block-diagonal covariance keeps the variances and refits each pair on its shared rows

## Context

The residuals of a factor model are close to independent, and the share classes, the listings and
the depositary receipts of one issuer are not. A diagonal residual covariance gives a hedged pair
of them too much risk. A full one gives each other pair an estimation error in place of a zero.
Issue #3006 adds `BlockDiagonalCovariance`, which keeps the correlations inside small blocks.

Two assets of one issuer often have different histories. An exponentially weighted covariance
divides the product of a pair by the variances of the two assets, and each variance reads the whole
history of its own asset. The correlation of a late listing with an old one then compares two
samples.

## Decision

1. **The estimator is a wrapper, `BlockDiagonalCovariance(; ce, ...)`.** The variances are those of
   `ce`, bit for bit. The blocks and the correlations inside them are the only things that it
   computes. `var`, `std` and `variance_series` are calls of `ce`.
2. **A block comes from a Known Group, from a Correlation Link, or from both.** A Known Group is a
   fact of the caller: the field `group` names a categorical Panel Field, or the keyword `groups`
   gives codes. No rule splits a Known Group. A Correlation Link is an inference from the
   correlations, `CorrelationLinks(; linkage, t)`.
3. **The links are clustered, and `CompleteLinkage()` is the default.** Each pair of units has the
   distance `1 - abs(r)` when every pair of assets of the two units is a link, and two otherwise.
   The tree is cut at one. Under complete linkage, each pair of units of a block is then linked.
   Single linkage gives the connected components, where a chain of links joins two assets that do
   not correlate.
4. **The cutoff of a link is a type, `AbstractLinkThreshold`.** The default,
   `AdaptiveLinkThreshold(; t = 0.5, c = 5)`, is the larger of `t` and `c / sqrt(n)`, where `n` is the
   effective number of observations of the pair. A number is a fixed cutoff. What `n` counts is a
   type, `AbstractLinkCountRule`, in the field `count` of the threshold. `SharedObservationCount()`,
   the default, counts the rows that the pair shares, because they give the correlation its error.
   `OwnObservationCount()` counts the rows of each asset and takes the smaller number.
5. **The correlation inside a block is a type, `AbstractBlockCorrelation`.** `PairwiseRows()`, the
   default, refits `ce` on the rows that each pair shares. `JointRows()` refits it one time on the
   rows that all the assets of the block share, so the matrix of the block is positive semidefinite
   by construction, and it can have few rows. `nothing` keeps the entries of `ce`. A pair that
   shares each row of each of its assets, and `min_obs` of them, needs no refit, because its entry
   reads the same rows.
   `ExpWeightedCovariance` repairs its whole matrix last, so that entry can differ a little from the
   number of a refit. A pair needs `min_obs = 10` shared rows for a refit, a field of the rule.
   The `min_obs` of `ce` does not raise that count. The window of a windowed `ce` is resolved one time over the sample, and each
   refit reads shared rows inside it.
   A pair with no refit takes the rule of the field `unfitted`. `KeepInnerEntry()`, the default,
   keeps the entry of `ce`. `StatedCorrelation(; rho)` gives the pair a number of the caller, for a
   pair of a Known Group alone. Its field `inferred` holds the rule of the other unfitted pairs of a
   block, `KeepInnerEntry()` by default. A second `StatedCorrelation` there gives them a number of
   their own, which can be the same one. It states one number, so a third level is refused.
   The repair of the block runs after the rule.
   A pair with no refit makes no Correlation Link, under each count rule and under a fixed cutoff: it
   shares fewer rows than `min_obs`, or its fit gives no finite correlation. Such a pair is in a block
   only through the links of other assets, which `CompleteLinkage()` does not allow. With few shared rows, its
   entry is a few products over the variances of two whole histories, and a stated number is no
   evidence. A smaller `min_obs` admits such a link. The rule holds for two assets with the same
   valid rows too, because chance does not depend on the pattern of the rows. It moves no pair of a
   Known Group. `bcor = nothing` has no `min_obs`, so it refuses no pair. The refit already counts the
   shared rows, so it takes this decision, with no second pass. The cost for a Known Group is that one
   member with few shared rows keeps the whole group apart from an asset that correlates with the
   other members, because every pair of two units must be a link.
6. **The history of a Known Group pair starts at its label.** The rows before the last stretch in
   which the two assets share a label are left out. A new code that the two take together ends no
   history, so a rename of a group and a new listing beside it reset nothing.
7. **A label must come from the raw input.** An observed cell gives one, and so does a cell that a
   directional fill carried in one stretch of activity. The constant of a `ConstantPanelFill` and a
   Placeholder name no group. Each asset with a blank label would otherwise share one block. An
   inactive cell gives no label.
8. **The repair runs on the correlation of one block**, and the diagonal does not move. The default
   is `ClippedNearestCorrelation`.
9. **The variance before the warm-up has its own verbs**, `warmup_variance` and
   `warmup_variance_series`. The number comes from the state that the published variance reads, in
   the same pass, so it is not a second fit with a smaller `min_obs`.

## Measurements

The root mean squared error of the correlation of two assets of Normal returns over 400 draws, with
400 observations of the first asset, `n` of the second, and a half-life of 40:

| Volatility | True correlation | `n` | Entry of `ce` | Refit on the shared rows |
| --- | --- | --- | --- | --- |
| Constant | 0.6 | 45 | 0.121 | 0.098 |
| Constant | 0.6 | 80 | 0.087 | 0.077 |
| Constant | 0.6 | 300 | 0.0585 | 0.0584 |
| Constant | 0.95 | 45 | 0.065 | 0.016 |
| Constant | 0.95 | 80 | 0.0375 | 0.0125 |
| Constant | 0 | 45 | 0.1445 | 0.1433 |
| Three times higher in the last 60 rows | 0.6 | 45 | 0.178 | 0.098 |
| Three times higher in the last 60 rows | 0.95 | 45 | 0.050 | 0.016 |
| Three times higher in the last 60 rows | 0.95 | 80 | 0.050 | 0.014 |

In the row with the higher volatility and a correlation of 0.6, the mean of the entry of `ce` is
0.72. With the default cutoff, no pair of a true correlation of zero was linked in 200 draws, and
each pair of 0.95 was, in each of the cases.

The fewest shared rows of a refit, `min_obs`, comes from the error of the variance of the difference of
two assets with a variance of one, which is two times the error of the correlation. Each asset has
250 observations and the pair shares `n` of them, over 4000 draws, with a half-life of 40:

| `n` | Entry, 0 | Refit, 0 | Entry, 0.5 | Refit, 0.5 | Entry, 0.95 | Refit, 0.95 |
| --- | --- | --- | --- | --- | --- | --- |
| 3 | 1.09 | 1.42 | 1.01 | 1.29 | 1.00 | 0.55 |
| 5 | 0.92 | 1.00 | 0.83 | 0.86 | 0.79 | 0.23 |
| 6 | 0.84 | 0.89 | 0.76 | 0.74 | 0.72 | 0.16 |
| 8 | 0.74 | 0.75 | 0.68 | 0.62 | 0.61 | 0.12 |
| 10 | 0.66 | 0.66 | 0.64 | 0.53 | 0.57 | 0.09 |
| 20 | 0.47 | 0.46 | 0.49 | 0.36 | 0.40 | 0.05 |
| 40 | 0.33 | 0.33 | 0.35 | 0.25 | 0.28 | 0.04 |

The two counts of the cutoff differ for two calendars. The table gives the share of the pairs that
link over 400 draws, with about 200 rows of each asset, `n` shared rows, a constant volatility and a
half-life of 40:

| `n` | Shared, 0 | Own, 0 | Shared, 0.6 | Own, 0.6 | Shared, 0.95 | Own, 0.95 |
| --- | --- | --- | --- | --- | --- | --- |
| 10 | 0.0 % | 12.0 % | 0.0 % | 68.0 % | 0.0 % | 100.0 % |
| 20 | 0.0 % | 4.0 % | 0.0 % | 72.5 % | 0.0 % | 100.0 % |
| 30 | 0.0 % | 1.0 % | 0.0 % | 78.0 % | 91.5 % | 100.0 % |
| 40 | 0.0 % | 0.0 % | 0.8 % | 83.2 % | 100.0 % | 100.0 % |
| 60 | 0.0 % | 0.0 % | 21.8 % | 88.0 % | 100.0 % | 100.0 % |
| 120 | 0.0 % | 0.0 % | 87.5 % | 93.5 % | 100.0 % | 100.0 % |

At 10 rows the refit is not worse at any of the three correlations. Under `SharedObservationCount()`,
the adaptive cutoff of a link is one or more for fewer than 26 rows, so such a refit makes no link of
its own there. The rule that a pair below `min_obs` makes no link then changes no result of the
default estimator.

With 500 observations of 500 assets and no gap, the wrapper and `ce` take the same time, about one
second, and the wrapper allocates 0.4 % more. With gaps in each asset, each pair is refitted, and the
time doubles.

## Considered options

- **A penalty on the matrix, such as a graphical lasso.** It moves each entry, the variances too, and
  it reads no label.
- **A threshold on each entry, with no blocks.** The result is not positive definite, and its repair
  moves every asset.
- **The entry of `ce` makes the link of a pair below `min_obs`.** It finds a true link from a few
  shared rows, and it links by chance. The table gives the share of the pairs with a true correlation
  of zero that link, over 2000 draws of the library with the two calendars above, under
  `OwnObservationCount()`. A fixed cutoff of 0.5 gives the same numbers. A larger `min_obs` does not
  help, because more pairs keep the entry: at 10 shared rows and the higher volatility, `min_obs = 40`
  gives 41.3 %, and the refit 14.3 %.

  | Shared rows | Constant volatility | Three times higher in the last 60 rows |
  | --- | --- | --- |
  | 1 | 44.5 % | 64.4 % |
  | 3 | 32.4 % | 60.9 % |
  | 5 | 23.6 % | 54.5 % |
  | 8 | 16.6 % | 44.6 % |

- **Average linkage as the default.** The mean distance of two groups can be under the cut when one
  pair of them is no link.
- **A label with no observation as its own group.** It is the rule of a categorical field for a
  reader of data, where a filled value counts. Here one constant would join each asset with no
  label.
- **A second fit with `min_obs = 1` for the variance of the warm-up.** The regime statistic reads
  `min_obs`, so the second fit gives another number, and it doubles the time.

## Consequences

- A window in which each cell of a label is a constant fill has no label. A fold of a
  cross-validation keeps the masks of the panel, so a forward fill from before the window counts only
  when an observed cell of the same label is in the window. The fit warns with the columns of the
  assets that lose a label in this way. A window inside the block estimator loses none, because the
  labels are read over the whole sample.
- `links = nothing` with no Known Group at the last observation is refused at the fit, and not by the
  constructor, because a call with codes alone is valid.
- A wrapper that reduces the panel itself, such as `CorrelationCovariance`, gives the inner estimator
  no panel. The field `group` then raises an error, and the keyword `groups` works.
- When the entries of `ExpWeightedCovariance` read the shared rows themselves (#3005), a refit of a
  linked pair repeats them. Only a Known Group pair whose label starts later still needs one.
- An online fit is not part of this decision. Until it exists, `Online` keeps a buffer of the rows
  and refits.
