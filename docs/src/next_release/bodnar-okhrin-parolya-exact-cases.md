```@meta
Description = "BodnarOkhrinParolya gives an estimate at a target of zero, and raises at equal sample means under every target."
```

# [BodnarOkhrinParolya at a target of zero and at equal means](@id migration-next-bodnar-okhrin-parolya-exact-cases)

Before, `ShrunkExpectedReturns` with `BodnarOkhrinParolya` raised a `DomainError` when the target was exactly zero, as for a `GrandMean` over sample means that sum to zero. It now returns the estimate that minimises the quadratic loss of the estimator there. `SteinShrinkage` with `BodnarOkhrinParolya` raised the same error when the part of the return forecast that the factors span was zero. It now returns the weight that minimises the same loss over `[0, 1]`. So a `CrossSectionalFactorPrior` with that rule and with no `rfe` now fits.

Before, `BodnarOkhrinParolya` with the `MeanSquaredError` target returned a value of rounding noise on many samples of one asset, and of several assets with equal sample means. Those samples have no estimate, and the docstring stated a `DomainError`. Each of them now raises that error. Take `BayesStein`, or `JamesStein` with its default `intensity`, for a sample of one asset.

Every other estimate of `BodnarOkhrinParolya` moves in the last bits, and is nearer to the exact value.
