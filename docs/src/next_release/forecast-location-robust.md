```@meta
Description = "The next release of PortfolioOptimisers.jl centres a covariance forecast evaluation on the location of a robust fit, and not on the sample mean of the window."
```

# [Next release: the forecast location of a robust estimator](@id migration-next-forecast-location-robust)

Read this section if you use [`covariance_forecast_evaluation`](@ref) with one of these estimators, alone, in a wrapper or as the `ce` of an [`EmpiricalPrior`](@ref):

- a robust estimator: [`MinimumCovarianceDeterminant`](@ref), [`TylerCovariance`](@ref), [`SCovariance`](@ref) or [`MMCovariance`](@ref);
- an estimator that takes its variances from a `ve` field, such as [`GerberCovariance`](@ref) or [`KendallCovariance`](@ref), when that `ve` does not centre on the sample mean.

An evaluation of a [`FactorPrior`](@ref) or a [`HighOrderFactorPriorEstimator`](@ref) also moves when a window has a gap in a factor return. The section [*A gap in a factor return*](@ref migration-next-forecast-location-robust-factor-gap) below states it.

An online evaluation of a bare [`EmpiricalPrior`](@ref), or of a [`HighOrderPriorEstimator`](@ref) over one, also moves while its `me` is in its warm-up, such as an [`ExpWeightedExpectedReturns`](@ref) with fewer observations than its `min_obs`. The prior prices no asset there, so the step has no score. The batch evaluation already gave no score. Before, the online evaluation scored the covariance alone.

Each other evaluation keeps its values, up to rounding.

## Scores that move

The evaluation centres the test rows on the location that the forecast is about. For these estimators it used the sample mean of the window. Outliers move the sample mean, and the robust scatter does not read it, so the score blamed a right matrix for a wrong centre.

The evaluation now reads the location of the fit. For a `ve`, it reads the centre of the `ve`, which is zero under [`PreCentred`](@ref).

This window has 400 rows, and 5 % of them are outliers at +0.30. The next 20 rows have no outlier.

```julia
ce = MinimumCovarianceDeterminant()
res = covariance_forecast_evaluation(ce, rd, IndexWalkForward(400, 20))
```

| Diagnostic of the step | Before | Now |
| --- | --- | --- |
| `mahalanobis_ratio` | 3.163 | 0.945 |
| `standardised_return` | -11.50 | -0.15 |
| `qlike` | -365.5 | -498.6 |

A right forecast has a ratio near 1. A comparison of a robust estimator with another one can change its order, so run it again.

## [A gap in a factor return](@id migration-next-forecast-location-robust-factor-gap)

A prior that reads factor returns drops each observation with a missing factor return. The evaluation did not drop it when it read the location. So a gap in one factor gave a location of `NaN`, and the step had no score. A gap in each factor at one observation raised an `IsEmptyError`.

The location now reads the observations that the prior kept, so each such step has a score. A [`HighOrderPriorEstimator`](@ref) over a [`FactorPrior`](@ref) moves in the same way. A summary over these steps reads more steps than before. The online schemes already dropped the observation, so their values do not move.

## An estimator of your own

Two names are public now, so that an estimator of your own can state its location: `PortfolioOptimisers.forecast_location` and `PortfolioOptimisers.robust_fit_keywords`. Their docstrings state the full contract.

An estimator that states no location keeps the sample mean, and it needs no change. If it centres on another vector, add a method that returns that vector:

```julia
function PortfolioOptimisers.forecast_location(ce::MyCovariance, X::PortfolioOptimisers.MatNum;
                                               dims::Int = 1, kwargs...)
    return my_centre(ce, X, dims)
end
```

A wrapper around another estimator adds two methods. The second one makes the matrix and the location of a robust estimator share one fit:

```julia
function PortfolioOptimisers.forecast_location(ce::MyWrapper, X::PortfolioOptimisers.MatNum;
                                               kwargs...)
    return PortfolioOptimisers.forecast_location(ce.ce, X; kwargs...)
end
function PortfolioOptimisers.robust_fit_keywords(ce::MyWrapper)
    return PortfolioOptimisers.robust_fit_keywords(ce.ce)
end
```

The `cov` of the wrapper must pass its `kwargs...` to the estimator that it holds.
