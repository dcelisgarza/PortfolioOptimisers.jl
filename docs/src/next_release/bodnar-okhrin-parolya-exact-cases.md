```@meta
Description = "BodnarOkhrinParolya gives an estimate at a target of zero and raises at equal sample means, and a count has the type of its moments."
```

# [BodnarOkhrinParolya at a target of zero and at equal means](@id migration-next-bodnar-okhrin-parolya-exact-cases)

Before, `ShrunkExpectedReturns` with `BodnarOkhrinParolya` raised a `DomainError` when the target was exactly zero, as for a `GrandMean` over sample means that sum to zero. It now returns the estimate that minimises the quadratic loss of the estimator there. `SteinShrinkage` with `BodnarOkhrinParolya` raised the same error when the part of the return forecast that the factors span was zero. It now returns the weight that minimises the same loss over `[0, 1]`. So a `CrossSectionalFactorPrior` with that rule and with no `rfe` now fits.

A sample of one asset, and a sample of several assets with equal means, has no estimate under `BodnarOkhrinParolya`, and the docstring stated a `DomainError`. Before, many of those samples returned a value of rounding noise, under each of the three targets. The means of several assets can be equal in exact arithmetic and differ in the last digits, because each sum rounds on its own. Now, such means count as equal when they differ by no more than the rounding of their computation, and the sample raises the error. `JamesStein` with `intensity = nothing` or with `NonNegativeIntensity` now raises its own error on such means too, where its intensity has no finite limit. Take `BayesStein`, or `JamesStein` with its default `intensity`, for such a sample.

The library measures that rounding for a mean that `SimpleExpectedReturns` takes from the data, also inside `ExcessExpectedReturns` or `WindowedExpectedReturns`. The means of another estimator, such as `CustomValueExpectedReturns`, must be equal bit for bit for the error. When they are only near each other, the estimate is finite and very large. Sample means that differ by more than their rounding keep their estimate.

Before, a sample mean with an entry that is not finite could raise an `ArgumentError` under `GrandMean` and `VolatilityWeighted` when the covariance was finite. Now, `ShrunkExpectedReturns` gives `NaN` at every asset there, as it does for a covariance with such an entry.

Every other estimate of `BodnarOkhrinParolya` moves in the last bits, and is nearer to the exact value.

## The count of a prior result has the type of its moments

Before, the number of observations of a prior result with no observation weights was an `Int`. It now has the type of the moments: a `Float32` for `Float32` moments, and a `Float64` for `Float64` moments. `effective_observation_count` of a `PriorExpectedReturns` thus gives `60.0` where it gave `60`. A rule that reads the count of a `Float32` prior, such as `RateRadius` or `DualNormRadius`, now computes in `Float32`, and its result moves by less than `1e-7` of its value. A result over a `Float64` prior does not move.
