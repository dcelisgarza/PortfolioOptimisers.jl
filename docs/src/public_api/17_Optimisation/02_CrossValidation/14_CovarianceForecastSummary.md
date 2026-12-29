```@meta
Description = "Covariance forecast summary, public API of PortfolioOptimisers.jl: AbstractStepWeighting, DegreesOfFreedomStepWeighting, EqualStepWeighting, …"
```

# Covariance forecast summary

Three functions read a [`CovarianceForecastEvaluationResult`](@ref). [`covariance_forecast_summary`](@ref) returns a result with one entry per evaluation in each column, so you can put two forecasts side by side. [`covariance_forecast_comparison`](@ref) tests the difference between the losses of two forecasts at each step, with a Diebold-Mariano-West statistic whose p-value comes from a test of the mean, [`WildBootstrapMeanTest`](@ref) by default. The loss compares a forecast with a proxy of the true covariance, so its level alone does not say how good a forecast is, but the difference between two forecasts does. [`covariance_forecast_portfolio`](@ref) scores the stored forecasts again on a new test portfolio.

The summary and the calibration figure weight each step in the mean of a ratio by an [`AbstractStepWeighting`](@ref). [`DegreesOfFreedomStepWeighting`](@ref), the default, weights a step by its degrees of freedom, which gives the mean of least variance. [`EqualStepWeighting`](@ref) gives the plain mean over the steps.

```@docs
AbstractStepWeighting
DegreesOfFreedomStepWeighting
EqualStepWeighting
covariance_step_weights
CovarianceForecastSummaryResult
CovarianceForecastComparisonResult
covariance_forecast_summary
covariance_forecast_comparison
CovarianceForecastPortfolioResult
covariance_forecast_portfolio
```

## References

```@bibliography
Pages = [@__FILE__]
Canonical = false
```
