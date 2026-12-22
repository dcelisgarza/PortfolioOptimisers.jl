```@meta
Description = "Migration: the variance of a constant asset is exactly zero, and not rounding noise, so an estimate that divided by that noise moves or raises."
```

# [The variance of a constant asset is exactly zero](@id migration-next-constant-column-mean)

The mean of a constant is that constant, but the sum of the observations divided by their count can miss it in the last digit. Before, a constant asset, such as cash at a return of `0.03`, then had a variance of about `1e-35` and not zero, and a covariance of the same order with each asset. An estimator that divides by the variance, or that solves with the covariance matrix, read that noise as risk. Now the mean is the constant, and the variance and the covariances are exactly zero. This holds with observation weights, for a column with gaps, and for an incremental fit. A column that is not constant keeps its mean and its covariances bit for bit.

**These estimates now take the limit of a zero variance.** Before, they returned a value near it or raised a `SingularException`, by the rounding of the sample.

- `BayesStein`, `BodnarOkhrinParolya`, and the `VolatilityWeighted` target. The constant assets hold all of the weight of the target, in equal shares.
- The box and the sampled radius of a `NormalUncertaintySet`. The bounds of a constant asset are zero in the covariance, and it adds nothing to the radius.
- `BayesianBlackLittermanPrior` with a constant factor. The factor keeps its mean, and the views update the other factors.
- `LoGo`. The graph holds the other assets alone, and the row of the constant asset is zero.
- `GeodesicShrinkageCovariance` with an `IdentityTarget`, a `ScaledIdentityTarget` or a `DiagonalTarget`. The row of the constant asset is exactly zero, and `cor` gives it a `NaN` row, as the other estimators do. Before, its correlations were rounding noise of any size, such as `-0.86`, at every constant and at zero too. A clustering that reads this estimator now leaves the constant asset out.

**These calls now raise on a constant asset, where they returned a value from noise before.** An asset at a constant return of exactly zero already raised.

- A view of a Black-Litterman prior that reads constant assets or constant factors alone, such as `"cash == 0.001"`. The update raises a `SingularException`. Remove the view, because the return of a constant asset is known. A view that also reads another asset gives the same result as before.
- `LoGo` with fewer than nine assets that are not constant raises a `DimensionMismatch`.
- `GeodesicShrinkageCovariance` with a `ConstantCorrelationTarget` raises a `DomainError`. Remove the asset, or take a `ScaledIdentityTarget`.
- `DualNormRadius` over a universe where every asset is constant. The radius is exactly zero, and the slot that takes it raises a `DomainError`, because a radius must be positive. State a number for the radius there. The sampled radius of an ellipsoidal `NormalUncertaintySet` raises the same error there.
- `RadialTailDecay` over a universe with a constant asset raises a `SingularFitError`.

**These numbers move on a constant series.** A standardised third moment is `NaN`, where it was a value such as `-0.99`. `StandardisedValue` divides by `sqrt(eps())`, where it divided by the noise. `HacineGharbiRavier` gives one bin to a pair with a constant. `CorrelationMatch` reads a correlation of zero for a constant window. A factor attribution gives a constant factor a volatility of zero and a correlation of `NaN`.
