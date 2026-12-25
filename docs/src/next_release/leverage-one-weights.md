```@meta
Description = "Migration: an asset that is alone in its industry no longer stops the default OrthogonalUncertaintySet, and it no longer has a weight in the diagnostics that InverseIdiosyncraticVarianceMetric weighs."
```

# [An asset that is alone in its industry and the inverse variance metric](@id migration-next-leverage-one-weights)

An asset that is alone in a level of a one-hot factor, such as the only member of an industry, is a Leverage-One Pair. The fit of a [`CrossSectionalFactorPrior`](@ref) reproduces its return, so its residual is zero and its idiosyncratic variance states nothing about the asset. [`InverseIdiosyncraticVarianceMetric`](@ref) inverted that variance. It now reads the mark that the fit gives the asset.

**An [`OrthogonalUncertaintySet`](@ref) with its default metric now fits.** Before, [`ucs`](@ref), [`mu_ucs`](@ref) and [`sigma_ucs`](@ref) threw a `DomainError` when such an asset was in the universe, and so did [`optimise`](@ref). Now the asset takes the inverse of the mean variance of the other assets. The asset has a direction of the factor span of its own, so this value changes neither set. A variance of zero at any other asset still throws.

The sets of an asset that lost its last sibling keep their values to round-off, although its variance is positive. They move only when the loadings of the latest observation hold a sibling that the fit did not read, such as an asset of the same industry outside the estimation universe.

**The diagnostics that this metric weighs now leave the asset out.** Before, the result depended on the history of the asset:

| History of the asset | Its variance | Weight before | Weight now |
| --- | --- | --- | --- |
| Alone from its first observation | zero | `Inf`, so the asset was left out | `NaN`, so the asset is left out |
| Alone after it had a sibling | positive, and it decays | positive, and it grew | `NaN`, so the asset is left out |

The results of the second row move when you pass `weighting = InverseIdiosyncraticVarianceMetric()` to one of these functions:

- [`exposure_correlation`](@ref), [`exposure_stability`](@ref), [`exposure_dispersion`](@ref), [`exposure_coverage`](@ref) and [`factor_model_summary`](@ref),
- [`forecast_ic`](@ref), [`forecast_coverage`](@ref), [`forecast_calibration`](@ref), [`forecast_holding_period`](@ref), [`forecast_decay`](@ref) and the other diagnostics of a forecast that take `weighting`.

In a panel of 40 assets, an asset that was alone for its last 119 observations held 12.4 % of the weight of the last one. The correlation of the two style exposures there was 0.160 and is now 0.139. The dispersion of the first style was 1.043 and is now 1.071.

**An asset with no return at an observation keeps the mark of its last residual.** Its variance there is the variance of the observation before. When that variance is of a Leverage-One Pair, the fit of a Return Forecast and the idiosyncratic diagnostics now leave it out too. Before, a variance of zero there threw a `DomainError` in the fit of an [`ExpWeightedReturnForecast`](@ref), and a positive one entered the result.
