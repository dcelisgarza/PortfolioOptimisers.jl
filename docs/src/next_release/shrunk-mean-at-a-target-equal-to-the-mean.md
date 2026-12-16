```@meta
Description = "Migration: a shrunk expected returns estimator returns the sample mean where its target equals the sample mean or its covariance is exactly zero, in place of a raise."
```

# [A target equal to the sample mean gives the sample mean](@id migration-next-shrunk-mean-at-a-target-equal-to-the-mean)

Before, `ShrunkExpectedReturns` with `JamesStein` raised a `DomainError` when the target was equal to the sample mean, as at one asset under `GrandMean` or `VolatilityWeighted`, or when every asset had the same mean under `GrandMean`. A constant series whose column means are exact has an exactly zero covariance. At one asset, or when every asset had the same mean, it raised the same `DomainError` under `JamesStein`. It raised a `SingularException` under `BayesStein` and under the `VolatilityWeighted` target. `SteinShrinkage` with `BodnarOkhrinParolya` raised a `DomainError` when the part of the return forecast that the factors span was equal to the factor mean.

Now each of these calls returns the sample mean, or the weight one for `SteinShrinkage`. Every intensity gives the sample mean when the target is equal to it, and the intensity of an exactly zero covariance is zero. `JamesStein` still raises a `DomainError` when the target is equal to the sample mean and its `intensity` lets the intensity grow without a bound: `intensity = nothing` when the trace of the covariance is not twice its largest eigenvalue, and `NonNegativeIntensity` when the trace is more than twice that eigenvalue. The estimate has no limit there. The default `UnitIntervalIntensity` never raises there. A constant series whose column mean rounds, as it can for `0.03`, has a covariance that is not exactly zero, so it raises as before.

`GrandMean` and `VolatilityWeighted` now return the common value when every sample mean is equal. A rounded sum can miss that value by a unit in the last place, so such a sample can move by that unit. At one asset, `intensity = nothing` returned a very large value on some samples in place of its `DomainError`. `BodnarOkhrinParolya` with `VolatilityWeighted` returned a finite value there in place of its `DomainError`. Both now raise.

`SteinShrinkage` with `BodnarOkhrinParolya` raised a `DomainError` when the spanned part was another multiple of the factor mean. It now returns the weight zero there, the limit of the weight from every direction, when the factor covariance has rank two or more. A gap that rounded below zero gave the weight one, and now gives zero. At a factor covariance of rank one, every spanned part is such a multiple, so the rule raises a `DomainError` that asks for rank two or more, and `CrossSectionalFactorPrior` returns the `NaN` estimate with that cause. Before, it returned a value that the rounding of the gap decided. A spanned part of zero still raises.

A call that caught the `DomainError` of a one-asset sample to drop the asset now gets the sample mean of that asset.
