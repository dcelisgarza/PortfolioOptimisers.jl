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

## Amendment (2026-12-24, #3036, #3065)

Issue #3036 adds one correlation for each block, and issue #3065 the block average for an unfitted
pair.

### One correlation for each block

1. **`CommonCorrelation(; measure, bcor)` is a member of `AbstractBlockCorrelation`.** `measure` is a
   reduction of the correlations of the fitted pairs, `MeanValue()` by default, or a number. `bcor` is the rule
   that measures the pairs and decides the links, `PairwiseRows()` by default. One struct holds the two
   forms, because both need the measuring rule for the links.
   A reduction outside `[-1, 1]` is an error. A weighted mean of correlations near one can round above
   one, so the mean of a `MeanValue` is clamped to the range of the correlations that it reads. The range
   holds the mean of weights that are not negative. The constructor of the measure refuses a negative fixed
   weight, and the measure refuses one that a dynamic weight type gives. The clamp thus moves a mean by
   rounding alone.
2. **An unfitted pair is left out of the reduction and takes the number of its block.** A block with no
   fitted pair takes the rule in the field `unfitted` of `bcor`. With `bcor = nothing`, a pair is
   unfitted when `ce` gives it no finite entry, or when one of the two assets has a single value over the
   rows that they share and that `ce` reads. A weighted reduction whose weights are zero at every fitted
   pair has no value (ADR 0229), so the unfitted pairs take the same rule, and the fitted pairs keep their
   numbers. `ExpWeightedCovariance` writes zero for a pair with no shared
   row, and the mean of 0, 0.6 and 0.6 would be 0.4. A pair with one shared row is unfitted by the same
   rule.
3. **The check of `weak` reads the measured correlations.** The mean would hide the one low correlation
   that a wrong label gives. So the rule writes its number after the check, in `complete_block!`, and
   before the repair.
4. **The repair handles a number that no positive definite block has.** A block of `N` assets with the
   correlation `rho` has the eigenvalue `1 + (N - 1) rho` on the vector of ones and `1 - rho` elsewhere.
   The clip removes the first one when it is negative, and the unit diagonal then gives `-1 / (N - 1)`.
   The constructor cannot refuse such a number, because the links make the blocks at the fit. The mean of
   a joint fit is never below that limit. The mean of pairs that each read their own rows can be: three
   assets on three disjoint sets of rows, each pair at -0.98978, have a least eigenvalue of -0.98.
5. **`PairwiseRows()` stays the default.** The mean has a bias where the pairs of a block differ.

The root mean squared error of the correlations over 400 draws (60 at 40 assets) of Normal returns, all
assets with `n` rows. "Equal" has 0.6 at each pair, "range" has true correlations between 0.25 and 0.90,
and "groups" has 0.9 inside two halves of the block and 0.4 between them. The first number is that of
`PairwiseRows()` and `JointRows()`, which agree here, and the second is that of the mean:

| Assets | `n` | Equal | Range | Groups |
| --- | --- | --- | --- | --- |
| 3 | 10 | 0.220, 0.173 | 0.254, 0.244 | 0.227, 0.298 |
| 3 | 40 | 0.102, 0.080 | 0.119, 0.169 | 0.109, 0.252 |
| 3 | 200 | 0.045, 0.036 | 0.052, 0.147 | 0.050, 0.239 |
| 10 | 10 | 0.243, 0.142 | 0.276, 0.204 | 0.236, 0.297 |
| 10 | 40 | 0.107, 0.065 | 0.123, 0.155 | 0.106, 0.259 |
| 10 | 200 | 0.047, 0.029 | 0.052, 0.143 | 0.048, 0.251 |
| 40 | 10 | 0.238, 0.131 | 0.280, 0.199 | 0.224, 0.292 |
| 40 | 40 | 0.100, 0.047 | 0.118, 0.146 | 0.093, 0.257 |
| 40 | 200 | 0.047, 0.026 | 0.053, 0.138 | 0.042, 0.251 |

The error of one pair is near `(1 - rho^2) / sqrt(n)`, and the mean has an error near the standard
deviation `d` of the true correlations. The mean thus has the smaller error below about
`mean((1 - rho^2)^2) / d^2` rows: 26 to 28 for the range, 6 for the groups, and every count for equal
correlations. The scripts of the tables use the standard library alone, and not the package.

Refused forms:

- **`shrinkage_target` of a `ConstantCorrelationTarget` on the block.** One pair with no fit makes the
  whole target `NaN`. A test holds that the two agree on a block with no gap.
- **A flag on `PairwiseRows` and `JointRows`.** It is one flag on each rule, and it has no place for a
  number.
- **A mean weighted by the shared rows.** It is better for a block of 10 assets of which half have 10
  rows, and worse for a block of 3 assets with groups. It needs the counts in the reduction.

### The block average for an unfitted pair

1. **`BlockAverageCorrelation(; measure, unfitted)` is a member of `AbstractUnfittedPairRule`.** It gives an
   unfitted pair the mean of the fitted pairs of its block, and the fitted pairs keep their own numbers.
   `measure` is the reduction, as in `CommonCorrelation`, `PairwiseCorrelation` and `CorrelationComponents`.
   `KeepInnerEntry()` stays the default of `PairwiseRows` and `JointRows`.
2. **The public verb `unfitted_correlation` still reads one pair.** The rule needs the block, so the verb
   returns `NaN` for it, and `complete_block!` writes the number when the block is known. For each other
   rule that step does nothing.
3. **A block with no fitted pair takes the rule in the field `unfitted` of the rule**, `KeepInnerEntry()`
   by default. A second block average there is refused, also inside a `StatedCorrelation`, because it has
   no pairs to read either.
4. **`StatedCorrelation(; rho, inferred = BlockAverageCorrelation())` works.** The stated number of a
   Known Group does not enter the mean.
5. **Under `JointRows()` the rule acts in a block with no joint fit.** The joint rows are too few, or the
   joint fit is not finite. Such a block keeps the entries of `ce`, so the question for each pair is
   whether `ce` measured it on the rows that the pair shares. A pair is unfitted by the three cases of the
   decision above, for this rule as for each other. Take assets A and B with 12 shared rows and a
   correlation of 0.745, B and C with 100 rows and 0.650, and C flat over the rows of A. The joint fit is
   not finite. AC takes the mean of 0.698, and BC keeps its 0.650. A block with a finite joint fit has no
   unfitted pair.
6. **The check of `weak` reads the fitted pairs alone.** An average of other pairs says nothing about the
   label of an unfitted pair. A block with no fitted pair has no average. The check then reads the numbers
   that the pairs take from the inner rule, so the same estimate gives the same warning as the default
   rule. A stated number gives none. This holds for `CommonCorrelation` too.
7. **A measured zero stays in the mean, and an entry that `ce` does not give does not enter it.** The verb
   `mark_gaps!` of the decision above tells the two apart. It also acts for a `CommonCorrelation` over
   `bcor = nothing`.
8. **Fixed weights of a reduction hold one weight for each pair of a block.** The weights of the unfitted
   pairs are cut, as `PairwiseCorrelation` does for an undefined correlation.

The root mean squared error of the correlations over 20000 draws of Normal returns. Each second asset of
the block has 5 rows, and each other asset has 400. `min_obs` is 10. "Equal" and "groups" are the true
correlations above, and "range" is the product of two loadings, whose squares go from 0.25 to 0.90. The
entry of `KeepInnerEntry()` has a column for each `pair_variance` of an available-case `Covariance`:
"shared" is `SharedRowVariance()`, the default, and "own" is `OwnRowVariance()`.

| Assets | True | Entry, own | Entry, shared | `CommonCorrelation()` | `BlockAverageCorrelation()` |
| --- | --- | --- | --- | --- | --- |
| 3 | Equal | 0.322 | 0.320 | 0.032 | 0.032 |
| 3 | Range | 0.335 | 0.335 | 0.144 | 0.144 |
| 3 | Groups | 0.308 | 0.284 | 0.292 | 0.292 |
| 10 | Equal | 0.346 | 0.344 | 0.022 | 0.024 |
| 10 | Range | 0.360 | 0.362 | 0.147 | 0.136 |
| 10 | Groups | 0.333 | 0.315 | 0.251 | 0.223 |

The two entries have near the same error from 5 rows, because the volatility is constant. The mean at the
unfitted pairs alone has the smaller error where the pairs of the block differ, and the mean at every pair
where they are equal. In the block of 3 assets with groups, the shared entry is a little better than each
mean, because the late asset has a correlation of 0.9 with one asset and of 0.4 with the other.

## Amendment (2026-12-24, the slot of the Cross-Sectional Factor Prior)

`BlockDiagonalCovariance` is a choice of the slot `ce` of the Cross-Sectional Factor Prior (ADR 0257).
The prior fits the inner `ce`, completes it where a robust estimator leaves an asset out, and then takes
the blocks and their correlations. It scales them by its own variances, so the variances of the inner
`ce` do not reach the prior. Under an exponentially weighted variance estimator with
`centring = PreCentred()` in `ve`, `warmup_variance_series` gives the variances that standardise the
returns of the fit, which is the reader that point 9 was built for. The prior gives the Known Groups as
resolved labels, so `block_diagonal!` takes a `KnownGroups` in `groups` beside the codes.
