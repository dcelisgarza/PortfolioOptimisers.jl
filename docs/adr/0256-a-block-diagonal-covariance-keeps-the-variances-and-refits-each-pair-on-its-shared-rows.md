---
status: accepted
---

# A block-diagonal covariance keeps the variances and refits each pair on its shared rows

## Context

The residuals of a factor model are close to independent, and the share classes, the listings and
the depositary receipts of one issuer are not. A diagonal residual covariance gives a hedged pair
of them too much risk. A full one gives each other pair an estimation error in place of a zero.
Issue #3006 adds `BlockDiagonalCovariance`, which keeps the correlations inside small blocks.

Two assets of one issuer often have different histories. A covariance that divides the product of a
pair by the variances of the two assets, where each variance reads the whole history of its own
asset, compares two samples in the correlation of a late listing with an old one. `Covariance` with
a `CoveragePolicy` and the two exponentially weighted estimators do so under `OwnRowVariance()`.
Their default, `SharedRowVariance()` (#3005 and #3035, ADR 0181), reads the variances of the shared
rows. The exponentially weighted estimators still take each deviation from the location of a whole
history under `EstimatedCentring()`, and so does `Covariance` for a `SemiMoment`. A wrapper takes
any estimator, so it has a rule of its own for the correlation of a pair.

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
   reads the same rows. It does not read the same assets: the entry comes from a fit on every asset,
   and a refit reads the pair, or the block under `JointRows()`. `ExpWeightedCovariance` repairs its
   whole matrix last, so that entry can differ a little from the number of a refit. A `ce` that shrinks
   or denoises over every asset can differ more, and a gap then decides which of the two numbers a block
   gets. A pair needs `min_obs = 10` shared rows for a refit, a field of the rule.
   The `min_obs` of `ce` does not raise that count. The window of a windowed `ce` is resolved one time over the sample, and each
   refit reads shared rows inside it.
   **The shared rows are rows that `ce` reads.** With an active mask, an exponentially weighted
   estimator and `ResetCoverage()` restart an asset after its last inactive row, and `DecayCoverage()`
   and `ExpireCoverage()` keep the rows before it. `restarts_history(ce)` gives the answer, and a
   wrapper gives that of its inner estimator. The fallback is `true`, because each estimator reads
   the rows after the last inactive one. A wrong `true` leaves observations out. A wrong `false` counts
   rows that `ce` dropped, so it takes a placeholder for an estimate.
   In a block of `JointRows()` with no joint fit, each pair is judged on its own shared rows. It is
   unfitted when it shares fewer than `min_obs` of them, when one of its assets is constant over them,
   or when `ce` gives it no finite entry. A number of the caller thus reaches the same pairs under the
   two rules, up to a fit of the pair that fails for another cause.
   A pair with no refit takes the rule of the field `unfitted`. `KeepInnerEntry()`, the default,
   keeps the entry of `ce`. `StatedCorrelation(; rho)` gives the pair a number of the caller, for a
   pair of a Known Group alone. Its field `inferred` holds the rule of the other unfitted pairs of a
   block, `KeepInnerEntry()` by default. A second `StatedCorrelation` there gives them a number of
   their own, which can be the same one. It states one number, so a third level is refused.
   The repair of the block runs after the rule.
   A pair with no refit makes no Correlation Link, under each count rule and under a fixed cutoff: it
   shares fewer rows than `min_obs`, or its fit gives no finite correlation. Such a pair is in a block
   only through the links of other assets, which `CompleteLinkage()` does not allow. With few shared rows, its
   entry is a few products, over the variances of the same few rows or of two whole histories, and a
   stated number is no evidence. A smaller `min_obs` admits such a link. The rule holds for two assets with the same
   valid rows too, because chance does not depend on the pattern of the rows. It moves no pair of a
   Known Group. `bcor = nothing` has no `min_obs`, so it refuses no pair. The refit already counts the
   shared rows, so it takes this decision, with no second pass. The cost for a Known Group is that one
   member with few shared rows keeps the whole group apart from an asset that correlates with the
   other members, because every pair of two units must be a link.
6. **The history of a Known Group pair starts at its label.** The rows before the last stretch in
   which the two assets share a label are left out. A new code that the two take together ends no
   history, so a rename of a group and a new listing beside it reset nothing.
   **An inactive row ends no stretch of a label.** An inactive cell gives no label (item 7), and the
   pair shares no return there, so the row does not show that the two groups differ. The start passes
   over each row at which one of the two assets is inactive. Item 5 then decides alone, through
   `restarts_history(ce)`, whether the rows before an inactive stretch count. Known Groups from a Panel
   Field that changes with time thus give the same rows as the same groups from a vector of codes. A
   label that differs, or that is absent, at a row where both assets are active starts the pair after
   that row, for each `ce`.
7. **A label must come from the raw input.** An observed cell gives one, and so does a cell that a
   directional fill carried in one stretch of activity. The constant of a `ConstantPanelFill` and a
   Placeholder name no group. Each asset with a blank label would otherwise share one block. An
   inactive cell gives no label. The labels and the shared rows read one active mask: the keyword
   `active_mask` when the call has it, and the mask of the panel otherwise.
8. **The repair runs on the correlation of one block**, and the diagonal does not move. The default
   is `ClippedNearestCorrelation`.
9. **The variance before the warm-up has its own verbs**, `warmup_variance` and
   `warmup_variance_series`. The number comes from the state that the published variance reads, in
   the same pass, so it is not a second fit with a smaller `min_obs`.

## Measurements

The entry of `ce` has two forms, one for each `pair_variance` of `ExpWeightedCovariance`: "own" is
`OwnRowVariance()`, and "shared" is `SharedRowVariance()`, the default. The columns of the refit are
the same under both, because all the rows of a refit are shared. The tables of the two entries and
the refit ran the kernels of the library on the same draws.

The root mean squared error of the correlation of two assets of Normal returns over 400 draws, with
400 observations of the first asset, `n` of the second, and a half-life of 40:

| Volatility | True correlation | `n` | Entry, own | Entry, shared | Refit on the shared rows |
| --- | --- | --- | --- | --- | --- |
| Constant | 0 | 45 | 0.161 | 0.161 | 0.158 |
| Constant | 0.6 | 45 | 0.119 | 0.105 | 0.101 |
| Constant | 0.6 | 80 | 0.084 | 0.079 | 0.078 |
| Constant | 0.6 | 300 | 0.060 | 0.060 | 0.060 |
| Constant | 0.95 | 45 | 0.058 | 0.030 | 0.016 |
| Constant | 0.95 | 80 | 0.034 | 0.017 | 0.012 |
| Three times higher in the last 60 rows | 0.6 | 45 | 0.186 | 0.105 | 0.101 |
| Three times higher in the last 60 rows | 0.6 | 80 | 0.128 | 0.086 | 0.086 |
| Three times higher in the last 60 rows | 0.95 | 45 | 0.050 | 0.030 | 0.016 |
| Three times higher in the last 60 rows | 0.95 | 80 | 0.050 | 0.014 | 0.013 |

In the row with the higher volatility, 45 rows and a correlation of 0.6, the mean of the own entry is
0.73, and that of the other two is 0.60. The refit has half the error of the shared entry for a high
correlation and a late listing, because the location of the older asset reads 355 rows that the pair
does not share. Under `PreCentred()` the shared entry and the refit are equal to 2e-16. With the default
cutoff, no pair of a true correlation of zero was linked in 200 draws, and each pair of 0.95 was, in
each of the cases.

The fewest shared rows of a refit, `min_obs`, comes from the error of the variance of the difference of
two assets with a variance of one, which is two times the error of the correlation. The two assets are
on two calendars that share the last `n` of 400 rows, with about 200 rows of each, over 4000 draws,
with a constant volatility and a half-life of 40. No refit has a correlation on one row.

| `n` | Own, 0 | Shared, 0 | Refit, 0 | Own, 0.5 | Shared, 0.5 | Refit, 0.5 | Own, 0.95 | Shared, 0.95 | Refit, 0.95 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 1.20 | 2.00 | - | 1.18 | 1.91 | - | 1.22 | 1.24 | - |
| 2 | 1.10 | 1.43 | 2.00 | 1.02 | 1.31 | 1.93 | 1.01 | 0.60 | 1.25 |
| 3 | 1.00 | 1.17 | 1.41 | 0.91 | 1.03 | 1.27 | 0.87 | 0.37 | 0.54 |
| 5 | 0.84 | 0.89 | 1.00 | 0.76 | 0.75 | 0.84 | 0.71 | 0.20 | 0.22 |
| 6 | 0.79 | 0.82 | 0.90 | 0.72 | 0.69 | 0.75 | 0.65 | 0.17 | 0.18 |
| 8 | 0.70 | 0.71 | 0.76 | 0.65 | 0.58 | 0.62 | 0.57 | 0.12 | 0.12 |
| 10 | 0.62 | 0.63 | 0.67 | 0.60 | 0.51 | 0.53 | 0.51 | 0.10 | 0.09 |
| 20 | 0.45 | 0.45 | 0.46 | 0.43 | 0.35 | 0.35 | 0.33 | 0.06 | 0.05 |
| 40 | 0.32 | 0.32 | 0.33 | 0.29 | 0.25 | 0.25 | 0.20 | 0.04 | 0.03 |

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

At 10 rows the error of the refit is at most 9 % above that of each entry, and below the own entry
for a correlation that is not zero. Below 10 rows the entry of `KeepInnerEntry()` is the better one
against the refit. Under `SharedObservationCount()`,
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
  of zero that link, over 2000 draws with the two calendars above, under `OwnObservationCount()`. A
  fixed cutoff of 0.5 gives the same numbers. A larger `min_obs` does not help the own entry, because
  more pairs keep it: at 10 shared rows and the higher volatility, `min_obs = 40` gives 41.3 %, and the
  refit 14.3 %. The shared entry does not read the higher volatility, and it links more pairs from few
  rows: one shared row gives a correlation of one in size, so each pair links.

  | Shared rows | Own, constant volatility | Own, three times higher in the last 60 rows | Shared, constant volatility | Shared, three times higher |
  | --- | --- | --- | --- | --- |
  | 1 | 44.5 % | 64.4 % | 100.0 % | 100.0 % |
  | 3 | 32.4 % | 60.9 % | 50.8 % | 50.5 % |
  | 5 | 23.6 % | 54.5 % | 33.4 % | 33.3 % |
  | 8 | 16.6 % | 44.6 % | 17.7 % | 17.2 % |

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
- A `Covariance` and a `GeneralCovariance` fit the covered assets alone, and give the inner estimator no
  panel. The field `group` then raises an error that states this, and the keyword `groups` works. An
  `ImpliedVolatility` gives the fields of the covered assets, so `group` works in it (#3042). Issue #3088
  holds the decision that each plain estimator is to pass the cut panel in the same way.
- The entries of the two exponentially weighted estimators read the variances of the shared rows by
  default (#3005). Under `PreCentred()` a refit then repeats the entry, and only a pair of a Known Group
  whose label starts later still needs one. Under `EstimatedCentring()` the refit also takes the location
  over the shared rows, and the first table shows what that gains. The refit runs under both.
- The entries of `Covariance` with a `CoveragePolicy` read the shared rows by default too (#3035). For a
  `FullMoment` the two means also come from them, so a refit repeats the entry up to rounding, except for
  a pair of a Known Group whose label starts later. The rule `min_obs` still decides which pair can link.
- `KeepInnerEntry()` keeps what `ce` states. With one shared row, the default `ce` states a correlation of
  one in size, and a wrong sign in 10 % of the draws at a true correlation of 0.95.
  `StatedCorrelation(; rho)` is the rule for a caller who knows the relation of the group.
- An online fit is not part of this decision. Until it exists, `Online` keeps a buffer of the rows
  and refits. An estimator that names a `group` reads a Panel Field, so its buffer keeps the Panel
  Fields of each step too, and the refit reads the panel of the rows. A panel that does not change
  with time has no step, so the buffer skips it, and the keyword `groups` serves the read-out.

## Amendment (2026-12-24)

`BlockDiagonalCovariance` is a choice of the slot `ce` of the Cross-Sectional Factor Prior (ADR 0257).
The prior fits the inner `ce`, completes it where a robust estimator leaves an asset out, and then takes
the blocks and their correlations. It scales them by its own variances, so the variances of the inner
`ce` do not reach the prior. Under a `PreCentred()` `ve`, `warmup_variance_series` gives the variances that standardise
the returns of the fit, which is the reader that point 9 was built for. The prior gives the Known Groups as
resolved labels, so `block_diagonal!` takes a `KnownGroups` in `groups` beside the codes.
