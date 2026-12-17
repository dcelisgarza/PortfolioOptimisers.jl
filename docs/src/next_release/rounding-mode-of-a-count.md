```@meta
Description = "Migration: each reader that rounds a fraction or a quantile to a count takes a rounding field, a RoundingMode with the default RoundNearestTiesUp."
```

# [A count rounds by a rounding field](@id migration-next-rounding-mode-of-a-count)

Before, each reader that turned a fraction or a quantile into a count rounded by a fixed rule. A fraction of a set and a quantile of hops rounded to the nearest count, and an exact half rounded up. The default delay of the Gerber IQ decay and the default warm-up counts of the exponentially weighted estimators rounded the same way.

Now each of these readers takes a `rounding` field, a `RoundingMode`, with the default `RoundNearestTiesUp`. The default gives the same counts as before. `RoundDown` gives the floor, `RoundUp` the ceiling, and `RoundNearest` sends an exact half to the even count. A fraction of a set rounds exactly in every mode, so the product `0.575 * 100 = 57.49999999999999` does not hide a half.

| Type | What `rounding` rounds |
| --- | --- |
| `ActiveAssetsUncertaintyAlgorithm` | the `FractionOf` of `active`, to a count of assets or of long and short pairs |
| `HopCount` | the quantile of the hop separations of a `FractionOf` budget |
| `MultipleRandomised` | a `FractionOf` in `subset_size` or `window_size` |
| `SubsetResampling` | a `FractionOf` in `subset_size` |
| `ExpGerberIQDecay` | the default delay of `e = nothing` |

The keyword constructors of `ExpWeightedExpectedReturns`, `ExpWeightedVariance`, `ExpWeightedCovariance`, `RegimeAdjustedExpWeightedVariance` and `RegimeAdjustedExpWeightedCovariance` take a `rounding` keyword. It rounds the default `min_obs` and `regime_min_obs`, and it is not a field, because the constructor reads it once.

The changes that a call can meet:

- **A positional constructor takes one more argument.** `ActiveAssetsUncertaintyAlgorithm(active)` is now `ActiveAssetsUncertaintyAlgorithm(active, rounding)`, and `ExpGerberIQDecay(e, y)` is now `ExpGerberIQDecay(e, y, rounding)`. The positional `MultipleRandomised` and `SubsetResampling` take `rounding` after `seed`. The keyword constructors take `rounding` with its default, so a keyword call does not change. `HopCount(n)` keeps its form, and takes `rounding` as an optional second argument.
- **`gerber_iq_eps` takes the mode as a third argument.** Call `gerber_iq_eps(nothing, X, RoundNearestTiesUp)` for the default delay. A `GerberIQEpsilonEstimator` implements `gerber_iq_eps(e, X, rounding)` in place of `gerber_iq_eps(e, X)`, and receives the `rounding` of its `ExpGerberIQDecay`. A delay estimator that does not round ignores it.
- **A printed estimator shows the field.** The REPL form of each type in the table has one more line, `rounding`.
