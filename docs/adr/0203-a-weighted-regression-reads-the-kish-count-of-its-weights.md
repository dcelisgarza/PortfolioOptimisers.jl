---
status: accepted
---

# A weighted regression reads the Kish count of its weights

## Context

The fix of #1637 found
[#1640](https://github.com/dcelisgarza/PortfolioOptimisers.jl/issues/1640): a `LinearModel` or a
`GeneralisedLinearModel` fitted under probability weights that sum to one reads one observation.

GLM 1.9.5 reads every weight vector as frequency weights. It takes `nobs` as `sum(w)`, the residual
degree of freedom as `nobs - p`, and, for `LinearModel` and the Normal family, the dispersion as
`Σ w r² / (nobs - p)`. A family with a unit dispersion, such as Bernoulli or Poisson, takes
`vcov = inv(X'WX)`, so the scale of the weights sets its count through `X'WX` directly. The weights that the
library gives a regression through `factory` sum to one: the posterior probabilities of
`EntropyPoolingPrior` and `MeucciEntropyPoolingPrior`, and the pooled weights of
`OpinionPoolingPrior`. So every such fit had `dof_residual = 1 - p`, every p-value was `1.0`, and
the AIC and the BIC read one observation. A `StepwiseRegression` inside any of these priors found no
factor under its threshold, and fitted every asset on factor 1 alone. ADR 0116 saw the same effect
as a moved `:bic` set.

The scale of the weights moves no coefficient, because a weighted fit is invariant to a constant
scale of its weights. It moves only the count of observations that the inference reads. Two counts
were candidates:

- **The row count `T`.** Scale the weights to sum to `T`. Then
  `vcov = inv(X'WX) · Σ w r² / (T - p)`, which is exact when the weights are inverse variances.
- **The Kish count `T_e = (Σ w)² / Σ w²`.** Scale the weights to sum to `T_e`. Then
  `vcov = inv(X'WX) · Σ w r² / (T_e - p)`. For iid rows reweighted by fixed weights, this gives the
  exact variance `σ² / T_e` of a weighted mean, and the dispersion is unbiased. Under equal weights
  on `k` rows and none on the rest it is the fit of those `k` rows.

The weights of the library are scenario probabilities and decay weights on rows drawn alike. They
are not inverse variances.

## The measurement

A null test of the slope of `y = 1 + 0·x + ε`, with `T = 60`, 20 000 draws per scheme, at a nominal
size of 5 %:

| Weights | `T_e` | Sum one (before) | Scale to `T` | Kish |
| --- | --- | --- | --- | --- |
| uniform | 60.0 | 0.0 % | 4.9 % | 4.9 % |
| half-life 20 | 44.9 | 0.0 % | 9.0 % | 4.8 % |
| exponential tilt | 17.8 | 0.0 % | 25.0 % | 2.4 % |
| equal on 12 of 60 rows | 12.0 | 0.0 % | 42.7 % | 4.8 % |

The scale to `T` rejects a true null in up to 43 % of the fits, because it counts rows that carry
almost no weight. The Kish count stays at or below the nominal size.

## Decision

**A library regression target scales its weights to sum to their Kish count before the call to GLM,
and gives them to GLM as `StatsBase.FrequencyWeights`. Frequency weights pass unchanged.**

`glm_weights` in `src/05_Moments/20_Base_Regression.jl` holds the rule:

```julia
glm_weights(w::StatsBase.FrequencyWeights) = w
glm_weights(w::StatsBase.AbstractWeights) = StatsBase.fweights(w .* (sum(w) / sum(abs2, w)))
```

`glm_fit_kwargs` resolves a `DynamicAbstractWeights` against the design and applies `glm_weights`.
The `fit` methods of `LinearModel` and `GeneralisedLinearModel` both call it. An entry under
`weights` that is not an `ObsWeights` passes to GLM unchanged.

`FrequencyWeights` state a count, which is what GLM reads, so they are the door to any other count.
A caller who wants the row count passes `fweights(w .* (T / sum(w)))`.

## Consequences

- Uniform weights now give the inference of the unweighted fit, to rounding. A `StepwiseRegression`
  refitted inside a pooling prior with no views selects the factor sets of the unweighted fit.
- A stepwise set chosen under non-uniform weights moves, under the p-value rule and under `:aic`,
  `:aicc` and `:bic`. The coefficients of a fixed set do not move.
- The iterative fit of `GeneralisedLinearModel` stops when the change of the deviance is below
  `max(rtol · deviance, atol)`, and the deviance scales with the weights. The relative part does
  not move with the scale, but the absolute floor `atol` does not scale. A weighted fit can
  therefore stop at a different iteration than before, within that tolerance.
- The cross-sectional regression reads the coefficients alone, so its fits do not change.
- GLM gives no sandwich variance for probability weights. The Kish count is the correction that the
  model-based variance of GLM can carry. It is exact for an intercept and for equal weights on a
  subset of rows, and conservative on the tilted weights above.

## Alternatives considered

- **The row count `T`.** Rejected: the measurement above.
- **A field on the target that names the count.** Rejected: the kind of the weights already names
  it. `FrequencyWeights` are a count, and every other kind is a relative weight. A field would
  duplicate that choice.
- **The count of non-zero weights, as StatsBase corrects a variance under `ProbabilityWeights`.**
  Rejected: it is the row count whenever no weight is exactly zero, so it fails the same rows of the
  measurement as the scale to `T`.

## Related

- [ADR 0116](0116-a-prior-that-reweights-observations-works-on-the-axis-its-nested-prior-answered.md):
  its Context saw the `:bic` sets move under weights that sum to one.
- [ADR 0127](0127-the-compact-covariance-radius-is-sized-in-family-not-through-the-calibration-channel.md)
  and [ADR 0190](0190-a-regime-statistic-divides-by-the-bias-its-method-reads.md): the Kish count of
  observation weights elsewhere in the library.

## Amendment (2026-12-23)

[#3001](https://github.com/dcelisgarza/PortfolioOptimisers.jl/issues/3001): the estimators of
CovarianceEstimation.jl read their weights as GLM does. They take `StatsBase.FrequencyWeights`
alone, and they read the sum as the number of observations. The count sets the intensity of
`LinearShrinkage`, and the edge of `WoodburyEstimator` and of `AnalyticalNonlinearShrinkage`.

**The rule of this ADR now holds for a covariance estimator too.** `glm_weights` is
`kish_frequency_weights`, in `src/01_Base/09_ObservationWeights.jl`. `covariance_fit_weights(ce, w)`
gives a covariance estimator the form of the weights that it reads. It returns `w` for every
estimator that adds no method, and the extension for CovarianceEstimation.jl adds the methods. The
weighted `robust_cov` and `robust_cor` call it.

The scale comes last, after a window, a fold, a view or a sample buffer cut the weights. The Kish
count of a cut is not the sum of the scaled weights of the cut: with 200 weights of one decay, the
last 60 scaled weights sum to 54.98, and the Kish count of those 60 rows is 47.47.

The measurement of [#2999](https://github.com/dcelisgarza/PortfolioOptimisers.jl/issues/2999), with
`LinearShrinkage` to the common variance and the intensity `:lw`. Each cell is the true variance of
the minimum variance portfolio over that of the optimal one:

| Assets, half-life of 1000 rows | Sum of the rows | Kish count | Term by term |
| --- | --- | --- | --- |
| 100, 126 | 1.283 | 1.252 | 1.252 |
| 100, 40 | 1.919 | 1.461 | 1.455 |
| 300, 60 | 2.492 | 1.711 | 1.738 |

- **A whole count stays whole.** `AnalyticalNonlinearShrinkage` rounds the sum down. The rounded sum
  of equal weights is below the number of rows in about half of all cases, in `Float32`, `Float64`
  and `BigFloat` alike, so a wider type does not cure it. The extension reads a count that is whole
  but for rounding as that number. The comparison reads the count from sums with two corrections. The
  rounding of the count was at most 3.7 units for 60 to 1000000 equal weights in `Float32` and
  `Float64`, and the tolerance is 8 units of rounding of the type. With one correction, a count of
  100000 rows in `Float32` was 20 units off. The
  first form compared the plain sum, with 32 units and one more for each row in a type such as
  `BigFloat`. A plain sum follows the order in which Julia adds, and a process that checks each
  bound passed 32 units, so equal weights lost an observation there (#3060). A `Rational` count is
  exact and gets no tolerance. The default tolerance of `isapprox`
  is too wide in `Float32`: from a count of about 1450 it reads every count as whole. A count that is
  not whole keeps the rounding of the package.
- **A sample that is too small raises a `SingularFitError`**, through `assert_covariance_rows`, with
  and without weights. A `WoodburyEstimator` of rank `r` with no `σ²` divides its residuals by the
  count less `r`. Its count must be at least `r + 1`, and its rows of positive weight at least
  `r + 2` about a fitted centre, or `r + 1` about a given one. `AnalyticalNonlinearShrinkage` needs a
  count of 12. With at least as many assets as observations it needs 13 about a fitted centre,
  because the package takes the degree of freedom after its own check, and then fails with a
  `DomainError` at 12.
- **A count of `r + 2` for the `WoodburyEstimator`.** Rejected: decay weights worth 4 to 5
  observations at a rank of 3 give 1.03 to 0.86 for a true variance of 1. The two limits pass four
  equal weights and a fifth of 0.01, which give about 0.01. The maintainer decided on 2026-12-23 that
  the two limits stay as they are, and that a sentence in the docstring of `assert_covariance_rows`
  states this sample. No field sets the limit.
- **A field for the rounding.** Rejected: one estimator of another package reads an integer, and its
  package fixes the direction. A caller who wants another count states it with `fweights`.
- **A term by term intensity.** Rejected: the table shows no gain, and it copies the formula of the
  package for each target.
