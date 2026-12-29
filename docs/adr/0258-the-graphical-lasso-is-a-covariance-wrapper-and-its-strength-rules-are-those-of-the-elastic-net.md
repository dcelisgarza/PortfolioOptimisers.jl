---
status: accepted
---

# The graphical lasso is a covariance wrapper, and its strength rules are those of the elastic net

## Context

The library had no estimator with a sparse precision matrix (#2770). Two forms were asked for, one with
a strength that the user gives and one that picks it by a cross validation. The maintainer ruled on #2926
that the elastic net and the graphical lasso share one family of strength rules.

## Decision

1. **One estimator, `GraphicalLassoCovariance`, wraps any covariance estimator.** It takes the shape of
   `GeodesicShrinkageCovariance`. The gaps, the weights, the masks and the centre are the affair of
   its `ce`. The cross-validated form is a value of its `strength` field, `CrossValidatedStrength`, and not
   a second estimator.
2. **The penalty of the diagonal is a rule, and the default leaves the diagonal out.** The maintainer ruled
   on 2026-12-24 that both forms are offered behind a type. `OffDiagonalPenalty()`, the default, keeps the
   variances of `ce`, so `var`, `std` and `variance_series` solve nothing. The problem has a solution at each
   positive strength, because `(1 - t) S + t Diag(S)` is a positive definite point of the dual.
   `FullMatrixPenalty()` is the same problem on `S + γ I`. Its variances follow the strength, so the three
   verbs read the fit. The strengths of a path are the same in both forms, because only the entries off
   the diagonal set the largest one. The table under *Measurements* holds the losses.
   A constant asset has one exact answer under `FullMatrixPenalty()` with `scale = nothing`: the variance `γ`
   and the precision `1 / γ`. `PenalisedConstantAsset()`, the default of the field `constant`, gives it.
   `UnpenalisedConstantAsset()` keeps the variance of zero, for a universe that holds cash. A rule of the
   user adds a method of `constant_asset_variance`. A penalty of the user gives the exact answer, its
   strength on the diagonal, with no method of its own. Under `CorrelationScale()` the variance is
   `(1 + γ)` times zero, so each rule keeps zero. A variance is zero up to rounding, a standard deviation
   of `2 eps`, because the three Gerber estimators raise the standard deviation of a constant asset to `eps`.
   `GeodesicShrinkageCovariance` takes no rule, because each point of its geodesic before the target holds
   the zero exactly.
3. **The scale is a rule.** `CorrelationScale()`, the default, solves on the correlations, so the answer
   moves with the units of the assets. `nothing` solves the published problem on the covariances, where
   a pair of two quiet assets is cut first. A rule of the user adds a method of `penalty_scale`.
4. **The solver stops at the duality gap.** The gap has no unit and it bounds the error of the
   objective. It is per asset, plus a bound on its rounding that comes from the terms it sums, so
   no tolerance depends on the number type. The columns are lassos on the matrix of their products.
   An exact solve on the sign pattern ends each one, and an active entry is written on its bound. The gap is then
   quadratic in the error of a pass, and 1e-12 per asset takes 4 to 20 passes. Without the two steps
   it stalled near 1e-10 per asset. The connected components of the graph of the entries above the strength are solved
   apart, which changes no digit of the answer.
5. **A path starts from the last solution.** `(1 - t) S + t W` with `t = γ / γ₀` is positive definite and
   inside the bounds of the smaller strength.
6. **The score of a fold is the Gaussian loss of its test matrix on the scale of the problem.** Each part of a fold
   takes its own scales, so a change of volatility between the parts does not enter the score. A
   fold weighs as the observation weights of its test rows times the number of assets that it scores. The grid
   comes from the whole sample.
7. **The folds split the rows that the estimate reads.** A windowed `ce` cuts the sample to its window
   first, also inside a wrapper that gives the observations to its `ce` without change. An estimator that
   holds an index window in another place, such as the mean of a `Covariance`, is refused with the cure: put
   the window outside. A fold with a part that the inner estimator cannot fit is left out. `strict` holds for the
   estimate alone, because a pair of assets can share enough rows of the sample and too few of a part of it.
8. **A sample with no fold to score takes the largest strength and warns.** The estimate is then diagonal, the
   answer with the fewest parameters. The same rule holds for the elastic net by the design of #2926.
9. **The default strength is `MiddleOfPath(; ratio = 1e-2)`,** by the ruling of the maintainer on 2026-12-24.
   The ratio of `1e-3` of `ElasticNet` gives a strength that is too weak here: its loss is almost two times
   as high on 24 observations. The cross validation is better still on a short sample, and it costs a path
   for each fold. `ElasticNet` keeps its own default.
10. **A rule that reads the observations says so.** `reads_observations(strength)` is `false` by
   default. An incremental fit keeps the folded matrix alone, so it refuses such a rule, and `Online`
   carries it. `ElasticNet` refuses it until #2933 gives it a score.

## Measurements

A simulation of 12 assets draws normal samples from known covariance matrices of three kinds: one factor,
blocks, and a sparse precision matrix. The loss is the Gaussian loss for each asset against the known
matrix, less the loss of that matrix. Each cell is the mean over the kinds, with ten samples for each.

| Observations | `ratio = 1e-3` | `ratio = 1e-2` | Cross validation |
| --- | --- | --- | --- |
| 24 | 0.452 | 0.248 | 0.171 |
| 60 | 0.101 | 0.065 | 0.060 |
| 250 | 0.019 | 0.017 | 0.017 |

The two forms of the diagonal, each at its best strength:

| Observations | `OffDiagonalPenalty` | `FullMatrixPenalty` |
| --- | --- | --- |
| 8 | 0.418 | 0.340 |
| 24 | 0.155 | 0.149 |
| 60 | 0.055 | 0.057 |
| 250 | 0.016 | 0.018 |

Under cross validation, `CorrelationScale()` had a lower loss than the covariances in each of the nine
cases, so it stays the default scale.

## Consequences

- `CrossValidatedStrength`, `StrengthGrid`, `LowestError`, `StandardErrorRule` and `StrengthCurveResult` belong
  to the shared family. #2933 adds the score of the elastic net and the strength for each observation.
- The default grid of the graphical lasso holds 20 strengths down to 1 % of the largest one, because each
  strength is a whole solve for each fold. A `StrengthGrid` in the rule replaces it. A second
  simulation, with 10 assets, held it against a grid of 60 strengths down to 0.1 %. The loss was within 5 %
  in each of the 12 cases, and the larger grid was better by 2 to 5 % in the three cases of 20 observations.
- Nothing breaks. Each name is new.
- `fit_rows_message` of a windowed estimator reads the inner estimator of the window, with its weights cut to
  the rows. Before, it counted the weights of the whole sample, so a fold with too few rows raised.

## Amendment (2026-12-25): the reason for the bound of a zero variance (#3092)

Decision 2 states the bound of `2 eps` with the three Gerber estimators as its reason. They now scale
their covariance with the deviation of `ve`, so a constant asset has a variance of exactly zero there.
The bound stays, because a cash account needs it under every inner estimator. Its returns come from
rounded prices and differ in their last digits alone. Their standard deviation is then near `eps`, and
`iszero` misses it.

## Amendment (2026-12-29): the scaler, and the grid of the estimator (#2882, #2923)

The field `scale` of `GraphicalLassoCovariance` is `scaler`, and `CorrelationScale` is
`CorrelationScaler`. The field holds the rule that computes a scale, and in every other struct `scale`
is a number.

The field `grid` of `CrossValidatedStrength` no longer takes `nothing`. Its default is
`EstimatorStrengthGrid()`, which takes the grid of the estimator that is fitted, so the value states what
it does. An estimator with no grid of its own raises an `ArgumentError` that names it, before the first
fold is fitted.
