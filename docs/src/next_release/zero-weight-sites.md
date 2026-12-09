```@meta
Description = "Migration: observation weights with no entry above zero raise at the available-case fits, the logarithmic return and the feature collapse."
```

# [Observation weights with no entry above zero at more sites](@id migration-next-zero-weight-sites)

A view that cuts fixed weights to a window, a shared series gap and a `DynamicAbstractWeights` can give observation weights with no entry above zero. The previous release gave such weights a `SingularFitError` at the weighted moment fits and at the risk measures. More sites now give them the same meaning, so a prior gives the `NaN` estimate with the cause and a solve falls back. Three direct calls that returned `NaN` over such weights now raise the error:

- **A weighted fit with a `CoveragePolicy`** raises a `SingularFitError` when no asset has an observation of positive weight: `mean`, `var`, `std`, `cov`, `cor`, `coskewness` and `cokurtosis` of `SimpleExpectedReturns`, `SimpleVariance`, `Covariance`, `Coskewness` and `Cokurtosis`. Before, it returned `NaN` at every entry. An asset with no observation of positive weight among assets that have one is still `NaN`.
- **`expected_return` of a `LogarithmicReturn`** over such weights raises a `SingularFitError`, where it returned `NaN`. So does each measure that reads it, such as `ExpectedReturn` and `ExpectedReturnRiskRatio`.
- **A `FeatureDistance` with `AggregateFeatures(; alg = MeanCollapse())` or `AggregateDistances`** raises a `SingularFitError` over such weights, where its distances were `NaN`.

Code that reads such a `NaN` reads the error instead: catch `err isa SingularFitError`.
