```@meta
Description = "A covariance estimator that holds another one passes it each gap, mask and location question, so some results over gapped returns move."
```

# [The gaps and the location of a nested covariance estimator](@id migration-next-covariance-wrapper-gaps)

`CorrelationCovariance`, `GeodesicShrinkageCovariance`, `GraphicalLassoCovariance`, `WindowedCovariance` and `ImpliedVolatility` hold another covariance estimator. That inner estimator now states the location that the forecast is about. In the first four, it also decides what a gap in the returns does. Before, the outer estimator answered some of these questions itself, and its answer was wrong. `ImpliedVolatility` still reduces a panel to the assets with no gap, and it still refuses a gapped matrix.

With an inner estimator of the library and `dims = 1`, a sample with no gap and no mask keeps every bit of its `cov`, `cor`, `var` and `std`. The exception is an `ImpliedVolatility` over constant returns, below. One case with an inner estimator of your own moves too. `var` and `std` of a `WindowedCovariance` over an asset panel now call the `var` of the inner estimator. Before, they took the diagonal of its `cov`. The two differ when your `var` is not that diagonal.

**An `ImpliedVolatility` gives no variance to an asset with no correlation.** An asset with constant returns has no correlation, and no asset has one in a sample of one row. The `cov`, `var` and `std` of such an asset are now `NaN`, with a panel or with none, so a prior does not price it. Before, the matrix held the implied variance on the diagonal of a row of `NaN`. An implied volatility of zero keeps its variance of zero.

**These numbers move**, on an asset panel with gaps or with a mask that excludes a cell:

- `var` and `std` of a `WindowedCovariance`. A gap outside the window no longer removes the asset, so the variance is the diagonal of the `cov` of the same estimator. With a regime-adjusted inner estimator, `var` now reads the estimation mask too.
- Every verb of a `CorrelationCovariance` over a mask-aware or a windowed estimator, and a prior that holds one. The inner estimator now reads the gaps. Before, an asset with one gap was `NaN`.
- `variance_series` of a `GeodesicShrinkageCovariance` or a `CorrelationCovariance` over a windowed estimator. A gap before the window no longer removes the asset.
- `variance_series` of a `WindowedCovariance` over a `BlockDiagonalCovariance` with `links = nothing`, in a call with a matrix `groups` and no asset panel. A row whose window ends with no group is the variance of the inner estimator, as `var` of the same rows is. Before, it was `NaN`. This one needs no gap.
- `variance_series(ce, X, nothing)` of a `WindowedCovariance` or a `WindowedVariance` over an estimator that refuses a gap, such as `Covariance()`, and of a `GraphicalLassoCovariance` over one of them. A gap removes its asset from the windows that hold it, as `var(ce, X, nothing)` does. Before, the call raised an error.
- `cov` and `cor` of a `BlockDiagonalCovariance` over a `GraphicalLassoCovariance` that holds a `WindowedCovariance` or an exponentially weighted estimator. The fit of a pair on its shared rows now reads the window of the whole sample, and no longer the `min_obs` of the inner estimator, as with the other wrappers.
- `CrossSectionalFactorPrior` whose `ce` is a `WindowedCovariance` over a gap-aware estimator. A gap is now a gap. Before, the prior wrote a zero in it.
- `prior` of a returns matrix for a `HighOrderPriorEstimator`, with an `active_mask` and an entropy pooling or an opinion pooling prior that keeps only the last rows as scenarios. The co-moments now read the mask over those rows, as they read a panel. Before, an asset that is inactive only before them was `NaN` in `kt` and `sk`.
- `prior` of a `HighOrderFactorPriorEstimator` with as many factors as assets, an `active_mask`, and a `Coskewness` or a `Cokurtosis` with a `CoveragePolicy`. The co-moments of the factors no longer read the mask of the assets.
- A clustering, a network or a seriation whose `ce` is a `WindowedCovariance` over a gap-aware estimator. An asset with a gap now stays in the graph. Before, a fit dropped it with a warning, and a direct call raised an error.

**The forecast location moves**, with gaps or without. `forecast_location` and `covariance_forecast_evaluation` of these estimators, and of a `GeneralCovariance` over an estimator of the library, now centre the realised returns on the location of the inner estimator, over the observations of its window. Before, most of them centred on the mean of the whole sample. An evaluation over an inner estimator with `PreCentred()` centring moves most, because its location is zero.

**The intercept of a `DimensionReductionRegression` moves** when its `ve` is a `GeodesicShrinkageCovariance`, a `GraphicalLassoCovariance` or a `BlockDiagonalCovariance` over a `Covariance` with a mean estimator of its own. The regression now standardises about that mean.

**These calls now have an answer.** Before, each one raised an error:

- `cov` and `cor` of a `PortfolioOptimisersCovariance` around a `WindowedCovariance` over a gap-aware estimator, on returns with gaps.
- `forecast_location` of a weighted `Covariance` with a `CoveragePolicy`, and an evaluation of it. The location is the weighted mean of each asset over its own valid observations.
- `variance_series` of an estimator that gives a matrix `groups` to a `BlockDiagonalCovariance` with `links = nothing` in its `ce`, its `me` or its `ve`, such as a `Covariance`. A row with no group is `NaN`. The call can have an asset panel or none.
- `cov`, and `variance_series` with a panel or with none, of a `PortfolioOptimisersCovariance`, a `GeodesicShrinkageCovariance` or a `GraphicalLassoCovariance` over an `ImpliedVolatility`, when an asset has constant returns, and at the first row of the series. The assets with no correlation are `NaN`, and the matrix processing takes the others.
- `prior` of a `HighOrderFactorPriorEstimator` with an `active_mask` that excludes a cell. The mask describes the assets, and the co-moments of the factors no longer read it.
- Every moment over an asset panel with a gap and a `mean`, or an `estimation_mask`, that holds each asset. The estimator now gets the values of the assets that it fits.
- `ImpliedVolatility` over an asset panel, around a `BlockDiagonalCovariance`, with the codes `groups` and a gap, or with the name of a field of the panel in `group`.
- A call with `dims = 2` and a keyword of the table below, with the axes of the returns matrix that you pass. When the number of observations is the number of assets, the call raised no error and read the keyword with its axes swapped.

**With `dims = 2`, turn each mask, `iv` and a matrix `groups` as you turn the returns matrix.** The estimators of the table read them as `observations × assets` before, also with `dims = 2`. Such a call now raises a `DimensionMismatch`. When the number of observations is the number of assets, it raises no error and the result is wrong.

| Estimator | Keywords |
| --- | --- |
| `GerberCovariance`, `SmythBrobyCovariance`, `GerberIQCovariance` | `active_mask` and `mean`, for a `ve` or a `me` that reads it |
| `Coskewness`, `Cokurtosis` | `mean` |
| `TylerCovariance`, `SCovariance`, `MMCovariance`, `MinimumCovarianceDeterminant` | `active_mask`, `estimation_mask`, `iv` and a matrix `groups`, for a `me` or a `ve` that reads it |
| `prior` of a returns matrix, for `EmpiricalPrior`, the high order, Black-Litterman, entropy pooling and opinion pooling priors | `active_mask`, `estimation_mask`, `iv`, a matrix `groups`, and `E` for a prior that they hold |
| `prior` of a returns matrix, for `CrossSectionalFactorPrior` | `iv` |

So change the call from this form:

```julia
prior(EmpiricalPrior(; ce), transpose(X); dims = 2, active_mask = A)
```

to this one:

```julia
prior(EmpiricalPrior(; ce), transpose(X); dims = 2, active_mask = transpose(A))
```

A `mean` of `1 × assets` with `dims = 2` keeps its result.

**These calls now raise an error.** Before, each one gave a result:

- A windowed estimator, and `variance_series` of any estimator that refits each row, with a mask, `iv` or a matrix `groups` that has more or fewer observations than the returns. The error is a `DimensionMismatch`. Before, a longer keyword was cut to the first rows with no message, and these can be the wrong ones. Pass the rows of the keyword that belong to the returns. A windowed estimator, and each row of its `variance_series`, refuse an asset panel with another number of observations than the returns in the same way.
- `prior` of a `HighOrderPriorEstimator` over a prior that keeps only the last rows as scenarios, with a mask, `iv`, a matrix `groups` or an asset panel that has more or fewer observations than the returns. The error is a `DimensionMismatch`.
- `prior` of an `OpinionPoolingPrior` whose `pe1` drops scenarios, with a windowed `ce` or `me` in another prior of the pool, and a mask or an asset panel. The error is a `DimensionMismatch`. Before, the window read the wrong rows of the mask.
- A `Covariance` over a `GeodesicShrinkageCovariance`, a `GraphicalLassoCovariance`, a `CorrelationCovariance` or a `BlockDiagonalCovariance` that holds a robust estimator refuses a sample with too few observations for the centre of its `me`, with a `DomainError`. A `Covariance` over the robust estimator itself already refused it.
- `ExpWeightedVolatility` and `ExpWeightedResidualVolatility`, and their downside forms, refuse a `ce` that is a `CorrelationCovariance` or holds one, with an `ArgumentError`. Each variance of a correlation matrix is one, so the Descriptor was constant. Pass the estimator inside the `CorrelationCovariance`.
