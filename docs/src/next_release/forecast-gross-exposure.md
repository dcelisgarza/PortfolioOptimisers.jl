```@meta
Description = "The covariance forecast evaluation divides each test portfolio by its gross exposure, so a long-short portfolio has a finite reading with the correct sign."
```

# [The scale of a test portfolio in the covariance forecast evaluation](@id migration-next-forecast-gross-exposure)

`covariance_forecast_evaluation`, `covariance_forecast_step` and `covariance_forecast_portfolio` divide each test portfolio `w` by its gross exposure over the active assets, `sum(abs, w)`. Before, they divided it by its net exposure, `sum(w)`.

- **A long-only portfolio and the default inverse volatility portfolio** keep their values.
- **A long-short portfolio with a positive net exposure** keeps its standardised return. Its portfolio QLIKE moves by `2 * log(net / gross)`. For example, the portfolio `[1.3, -0.3]` moves by `2 * log(1 / 1.6)`, which is `-0.94`. A comparison of two forecasts on one portfolio does not change, because the two losses move by the same number at each step at which the two forecasts have the same active assets. Do not compare the level with one that an earlier version gave.
- **A net short portfolio** has a standardised return with the sign of the portfolio. Before, the sign was the opposite.
- **A dollar-neutral portfolio** has finite values. Before, they were `NaN`, or a loss that a rounding error moved by about 74.

A portfolio that holds no active asset at a step has `NaN` for its two values of the step, as before.
