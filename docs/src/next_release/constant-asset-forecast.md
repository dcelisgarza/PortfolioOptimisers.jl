```@meta
Description = "The next release of PortfolioOptimisers.jl: a covariance forecast evaluation scores the other assets when the universe holds cash."
```

# [A covariance forecast with a constant asset](@id migration-next-constant-asset-forecast)

**An evaluation with cash has a score.** A covariance forecast has a zero row for an asset with a constant return, so it has no inverse. Before, `covariance_forecast_evaluation` left each step of such a universe unscored, with a warning that the forecast was not positive definite. Now two cases follow.

- The test returns of the asset agree with its location. The step scores the other assets, as without the constant asset. `n_valid` counts those assets, and `diagonal_ratio` is `NaN` at the constant one. Inverse volatility gives the asset a weight of zero.
- A test return of the asset differs from its location. `mahalanobis_ratio` and `qlike` are `Inf` at that step, and so is the `diagonal_ratio` of the asset. A warning names the asset and the step. The means of a summary are then `Inf` too.

A test portfolio keeps its weight in the constant asset. A portfolio that holds constant assets alone has a `standardised_return` and a `portfolio_qlike` of `NaN` when they agree, and an infinite one when they move. When the moves sum to zero to round-off, the `standardised_return` is `NaN`, and the `portfolio_qlike` stays `Inf`. The comparison of two forecasts reads the same scores, so give the two forecasts one rule for cash: a shrunk covariance matrix can give cash a variance, and its QLIKE loss then counts one more asset.

The returns of cash that come from its prices differ in their last digits. The keyword `constant` of `covariance_forecast_evaluation` and of `covariance_forecast_step` takes the constant series rule that allows for that.

**`CovarianceForecastEvaluationResult` has a last field `constant`.** It holds the rule of the evaluation, and `covariance_forecast_portfolio` reads it. A call of the constructor by position needs the new argument, for example `PriceRatioRoundOff()`.
