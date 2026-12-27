```@meta
Description = "Migration: a covariance forecast evaluation refuses a test portfolio with an entry that is not finite, which it read with no message."
```

# [A test portfolio of a covariance forecast has finite weights](@id migration-next-finite-test-portfolio)

[`covariance_forecast_evaluation`](@ref), [`covariance_forecast_step`](@ref) and [`covariance_forecast_portfolio`](@ref) now throw an `IsNonFiniteError` when a test portfolio in `w` holds a `NaN` or an infinite entry. The error names the portfolio, `w` or `w[k]`, and its first bad asset. Before, `w = [1.0, NaN]` gave a number at each step where the second asset was not active, and `NaN` at each other step, with no message.

Write a weight of zero for an asset that the portfolio does not hold, for example `w = [1.0, 0.0]`.
