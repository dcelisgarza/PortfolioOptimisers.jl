```@meta
Description = "BodnarOkhrinParolya gives an estimate at a target of zero and raises at equal sample means, and a count has the type of its moments."
```

# [BodnarOkhrinParolya at a target of zero and at equal means](@id migration-next-bodnar-okhrin-parolya-exact-cases)

Before, `ShrunkExpectedReturns` with `BodnarOkhrinParolya` raised a `DomainError` when the target was exactly zero, as for a `GrandMean` over sample means that sum to zero. It now returns the estimate that minimises the quadratic loss of the estimator there. `SteinShrinkage` with `BodnarOkhrinParolya` raised the same error when the part of the return forecast that the factors span was zero. It now returns the weight that minimises the same loss over `[0, 1]`. So a `CrossSectionalFactorPrior` with that rule and with no `rfe` now fits.

A sample of one asset, and a sample of several assets with equal means, has no estimate under `BodnarOkhrinParolya`, and the docstring stated a `DomainError`. Before, some of those samples returned a value of rounding noise, most often with the `MeanSquaredError` target. Now, the error comes under each of the three targets when the computed means are equal. Take `BayesStein`, or `JamesStein` with its default `intensity`, for such a sample.

The means of several assets can be equal in exact arithmetic and differ in the last digits, because each sum rounds in the type of the data. Before, such a sample raised the error on some draws and returned a value of noise on the others. Now, it returns the exact estimate for the computed means, which is very large. When you need the error there, pass the data in a wider type: `Float64` in place of `Float32`, or `BigFloat` in place of `Float64`.

Before, a sample mean with an entry that is not finite could raise an `ArgumentError` under `GrandMean` and `VolatilityWeighted` when the covariance was finite. Now, `ShrunkExpectedReturns` gives `NaN` at every asset there, as it does for a covariance with such an entry.

Every other estimate of `BodnarOkhrinParolya` moves in the last bits, and is nearer to the exact value.

## The count of a prior result has the type of its moments

Before, the number of observations of a prior result with no observation weights was an `Int`. It now has the type of the moments: a `Float32` for `Float32` moments, and a `Float64` for `Float64` moments. `effective_observation_count` of a `PriorExpectedReturns` thus gives `60.0` where it gave `60`. A rule that reads the count of a `Float32` prior, such as `RateRadius` or `DualNormRadius`, now computes in `Float32`, and its result moves by less than `1e-7` of its value. A result over a `Float64` prior does not move.
