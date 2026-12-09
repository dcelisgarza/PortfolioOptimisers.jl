```@meta
Description = "Migration: observation weights with no entry above zero at the available-case fits, entropy pooling, calibration rules, log returns and feature collapse."
```

# [Observation weights with no entry above zero at more sites](@id migration-next-zero-weight-sites)

A view that cuts fixed weights to a window, a shared series gap and a `DynamicAbstractWeights` can give observation weights with no entry above zero. The previous release gave such weights a `SingularFitError` at the weighted moment fits and at the risk measures. These sites now give them the same meaning, so a prior gives the `NaN` estimate with the cause and a solve falls back.

- **A weighted fit with a `CoveragePolicy`** raises a `SingularFitError` when no asset has an observation of positive weight: `mean`, `var`, `std`, `cov`, `cor`, `coskewness` and `cokurtosis` of `SimpleExpectedReturns`, `SimpleVariance`, `Covariance`, `Coskewness` and `Cokurtosis`. Before, a direct call returned `NaN` at every entry, and a prior over such an estimator raised a `DomainError` on its observation count, so no fallback ran. An asset with no observation of positive weight among assets that have one is still `NaN`.
- **`EntropyPoolingPrior` and `MeucciEntropyPoolingPrior`** accept a `w` with no entry above zero, where the constructor raised an `ArgumentError` about `NaN` weights. Such a `w` stays as it is, and `prior` gives the `NaN` estimate with the cause.
- **The calibration rules** `RateSignificance`, `CountOf` with weights, `ConcentrationRadius`, `RateRadius`, `DimensionalRateRadius`, `DualNormRadius` and `TailTermParity` raise a `SingularFitError` over such weights. Before, the measure raised a `DomainError` on a `NaN` slot, and the solve stopped.
- **A `LogarithmicReturn` over such weights** has no value. A solve that reads the return raises a `SingularFitError` and falls back: `MaximumReturn`, `MaximumRatio`, `MaximumUtility`, `MaximumElementReturn` and a return bound. Before, JuMP raised an `ErrorException` about a `NaN` constant. A solve that does not read the return, such as `MinimumRisk` with no return bound, keeps its weights, as before. `expected_return` of such a term raises a `SingularFitError`, where it returned `NaN`.
- **`expected_return` of a `LogarithmicReturn` with a `DynamicAbstractWeights`** gives the value. Before, it raised a `MethodError` for any dynamic weights.
- **A `FeatureDistance` with `AggregateFeatures` or `AggregateDistances`** raises a `SingularFitError` over such weights, and a hierarchical solve falls back. Before, the mean collapse gave `NaN` distances, the median collapse and the active rows raised an `ArgumentError`, and the solve stopped.

Code that catches the error from one of these calls catches `err isa SingularFitError`.
