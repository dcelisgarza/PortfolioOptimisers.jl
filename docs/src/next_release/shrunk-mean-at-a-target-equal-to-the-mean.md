```@meta
Description = "Migration: a shrunk expected returns estimator returns the sample mean where its target equals the sample mean or its covariance is zero, in place of a raise."
```

# [A target equal to the sample mean gives the sample mean](@id migration-next-shrunk-mean-at-a-target-equal-to-the-mean)

Before, `ShrunkExpectedReturns` with `JamesStein` raised a `DomainError` when the target was equal to the sample mean, as at one asset under `GrandMean` or `VolatilityWeighted`, or when every asset had the same mean under `GrandMean`. A constant series, whose covariance is zero, raised the same `DomainError` under `JamesStein`, and a `SingularException` under `BayesStein` and under the `VolatilityWeighted` target. `SteinShrinkage` with `BodnarOkhrinParolya` raised a `DomainError` when the part of the return forecast that the factors span was equal to the factor mean.

Now each of these calls returns the sample mean, or the weight one for `SteinShrinkage`. Every intensity gives the sample mean when the target is equal to it, and the intensity of a zero covariance is zero. `JamesStein` still raises a `DomainError` when the target is equal to the sample mean and its `intensity` lets the intensity grow without a bound: `intensity = nothing` when the trace of the covariance is not twice its largest eigenvalue, and `NonNegativeIntensity` when the trace is more than twice that eigenvalue. The estimate has no limit there. The default `UnitIntervalIntensity` never raises there.

A call that caught the `DomainError` of a one-asset sample to drop the asset now gets the sample mean of that asset.
