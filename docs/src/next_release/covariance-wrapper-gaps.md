```@meta
Description = "A covariance estimator that holds another one passes each gap, mask and location question to it, so some results over gapped returns and some forecast evaluations move."
```

# [The gaps and the location of a nested covariance estimator](@id migration-next-covariance-wrapper-gaps)

`CorrelationCovariance`, `GeodesicShrinkageCovariance`, `WindowedCovariance` and `ImpliedVolatility` hold another covariance estimator. That inner estimator now decides what a gap in the returns does, and it states the location that the forecast is about. Before, the outer estimator answered some of these questions itself, and its answer was wrong. A sample with no gap and no mask keeps every bit of its `cov`, `cor`, `var` and `std`.

**These numbers move**, on an Asset Panel with gaps or with a mask that excludes a cell:

- `var` and `std` of a `WindowedCovariance`. A gap outside the window no longer removes the asset, so the variance is the diagonal of the `cov` of the same estimator. With a regime-adjusted inner estimator, `var` now reads the estimation mask too.
- Every verb of a `CorrelationCovariance` over a mask-aware or a windowed estimator, and a prior that holds one. The inner estimator now reads the gaps. Before, an asset with one gap was `NaN`.
- `variance_series` of a `GeodesicShrinkageCovariance` or a `CorrelationCovariance` over a windowed estimator. A gap before the window no longer removes the asset.
- `CrossSectionalFactorPrior` whose `ce` is a `WindowedCovariance` over a gap-aware estimator. A gap is now a gap. Before, the prior wrote a zero in it.
- A clustering, a network or a seriation whose `ce` is a `WindowedCovariance` over a gap-aware estimator. An asset with a gap now stays in the graph. Before, a fit dropped it with a warning, and a direct call raised an error.

**The forecast location moves**, with gaps or without. `forecast_location` and `covariance_forecast_evaluation` of these estimators, and of a `GeneralCovariance` over an estimator of the library, now centre the realised returns on the location of the inner estimator, over the observations of its window. Before, most of them centred on the mean of the whole sample. An evaluation over an inner estimator with `PreCentred()` centring moves most, because its location is zero.

**The intercept of a `DimensionReductionRegression` moves** when its `ve` is a `GeodesicShrinkageCovariance` over a `Covariance` with a mean estimator of its own. The regression now standardises about that mean.

**These calls now have an answer.** With `dims = 2`, a mask, a matrix of implied volatilities and a `mean` turn with the returns matrix. Before, such a call raised an error, or read the keyword with its axes swapped when the number of observations was the number of assets.

**This call now raises an error.** A `Covariance` over a `GeodesicShrinkageCovariance` or a `CorrelationCovariance` that holds a robust estimator refuses a sample with too few observations for the centre of its `me`, with a `DomainError`. A `Covariance` over the robust estimator itself already refused it.
