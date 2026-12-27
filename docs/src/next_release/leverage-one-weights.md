```@meta
Description = "Migration: an asset that is alone in its industry no longer stops the default OrthogonalUncertaintySet, and the inverse variance metric gives it no weight."
```

# [An asset that is alone in its industry and the inverse variance metric](@id migration-next-leverage-one-weights)

An asset that is alone in a level of a one-hot factor, such as the only member of an industry, has a leverage of one. The fit of a [`CrossSectionalFactorPrior`](@ref) reproduces its return, so its residual is zero and its idiosyncratic variance states nothing about the asset. [`InverseIdiosyncraticVarianceMetric`](@ref) inverted that variance. It now reads the mark that the fit gives the asset.

**An [`OrthogonalUncertaintySet`](@ref) with its default metric now fits.** Before, [`ucs`](@ref), [`mu_ucs`](@ref) and [`sigma_ucs`](@ref) threw a `DomainError` when such an asset was in the universe, and so did [`optimise`](@ref). A variance of zero at any other asset still throws.

**The new field `leverage_one_variance` states the variance that the set reads for such an asset.** The metric, an [`IdiosyncraticVarianceScaling`](@ref) and a [`ResidualInflation`](@ref) all read the value of the rule.

| Rule | Variance of the asset | When the latest loadings hold another asset of the same level |
| --- | --- | --- |
| [`MeanLeverageOneVariance`](@ref), the default | the mean variance of the other assets | the two assets share the penalty of the pair |
| [`ZeroLeverageOneVariance`](@ref) | zero, so its weight is infinite | the other asset pays the penalty alone |

```julia
OrthogonalUncertaintySet(; leverage_one_variance = ZeroLeverageOneVariance())
```

The two rules give the same sets when the latest loadings hold no other asset of the same level, because the asset then has a direction of the factor span of its own. They can differ when another asset of the industry is outside the estimation universe. They can also differ when an asset enters the industry at the latest observation, because the last fit reads earlier exposures. To write a rule of your own, subtype [`AbstractLeverageOneVariance`](@ref) and add a method to [`leverage_one_variance_value`](@ref).

The sets of an asset that lost its last sibling keep their values to round-off, although its variance is positive. They move only when the loadings of the latest observation hold another asset of the same level. The sets then read the mean variance, and not the variance that decayed.

**A positional call of the constructor takes a seventh argument.** The keyword form does not change.

| Before | Now |
| --- | --- |
| `OrthogonalUncertaintySet(q, method, scaling, kappa, metric, mtx_sqrt)` | `OrthogonalUncertaintySet(q, method, scaling, kappa, metric, mtx_sqrt, MeanLeverageOneVariance())` |

The type of the estimator has a seventh parameter, the last one. The order of the first six does not change.

**The diagnostics that this metric weighs now leave the asset out.** Before, the result depended on the history of the asset:

| History of the asset | Its variance | Weight before | Weight now |
| --- | --- | --- | --- |
| Alone from its first observation | zero | `Inf`, so the asset was left out | `NaN`, so the asset is left out |
| Alone after it had a sibling | positive, and it decays | positive, and it grew | `NaN`, so the asset is left out |

The results of the second row move when you pass `weighting = InverseIdiosyncraticVarianceMetric()` to one of these functions:

- [`exposure_correlation`](@ref), [`exposure_stability`](@ref), [`exposure_dispersion`](@ref), [`exposure_coverage`](@ref) and [`factor_model_summary`](@ref),
- [`forecast_ic`](@ref), [`forecast_coverage`](@ref), [`forecast_calibration`](@ref), [`forecast_holding_period`](@ref), [`forecast_decay`](@ref) and the other diagnostics of a forecast that take `weighting`.

In a panel of 40 assets, an asset that was alone for its last 119 observations held 12.4 % of the weight of the last one. The correlation of the two style exposures there was 0.160 and is now 0.139. The dispersion of the first style was 1.043 and is now 1.071.

**An asset with no return at an observation keeps the mark of its last residual.** Its variance there still comes from the residuals before the gap. When the asset was alone in its industry at the last of them, the fit of a return forecast and the idiosyncratic diagnostics now leave it out too, in a batch fit and in an online step. Before, a variance of zero there threw a `DomainError` in the fit of an [`ExpWeightedReturnForecast`](@ref), and a positive one entered the result.

**The factor returns under [`BlendedInverseVarianceWeights`](@ref) move when an asset is alone in its industry.** The second pass read the variance of the asset as it stood. The asset then took a share of the inverse variance part, and this share grew as the variance decayed. The weights of the other assets changed with it. Now the asset takes its capitalisation weight. The other assets share the rest of the total in the ratios that they have in a universe without it. A fit with one pass keeps its results, and so does a fit where no asset is alone in its industry.

The rule starts one observation after the asset lost its last sibling. At the first observation where the asset is alone, its variance last read a true residual, so the blend still reads that variance.

In a cross-section of 40 assets with `lambda = 0.5`, asset 40 was alone in its industry. Only its variance changes over the rows of this table:

| Variance of asset 40 | Return of the first style before | Now |
| --- | --- | --- |
| 0 | 0.000896 | 0.000805 |
| 1e-9 | 0.000896 | 0.000805 |
| 1e-6 | 0.000829 | 0.000805 |
| 1e-4 | 0.000807 | 0.000805 |
| a universe without asset 40 | 0.000805 | 0.000805 |

The industry keeps its return at each `lambda`. This holds too at the first observation of an asset that lists alone in its industry. Before, `lambda = 1` gave the industry no weight there, because the asset had no variance.

When another asset of the industry lists or comes back, the asset keeps its capitalisation weight for one more observation. The two then share the industry, and at `lambda = 0` their weights are the capitalisation weights. A delisting ends the mark when the variance estimator `ve` drops the history of the asset, as the exponentially weighted estimators do. The asset then lists again as a new asset. A [`SimpleVariance`](@ref) or a [`Covariance`](@ref) with `cvg = CoveragePolicy()` keeps the history. The variance after the new listing then comes from the residuals before the delisting, and the asset keeps its mark until its next residual. The asset can have a finite return while it is inactive, such as that of the day of the delisting. No variance reads that return, so it ends no mark.

The mark comes from the leverage check of the regression, so `CrossSectionalLinearRegression(; leverage = false)` keeps the results of before.

**The block of a [`CrossSectionalFactorPrior`](@ref) holds the active mask of its observations on every fit.** The field `amr` of the [`CrossSectionalFactorModel`](@ref) was `nothing` unless you passed `cache_reg = true`. The keyword now adds the history of the return forecast alone. When you build a block yourself and an inactive asset has a finite residual, pass `amr` too. Without it, each asset counts as active.

**A weight policy of your own that needs a second pass takes one more keyword.** The prior now gives the mask of the first pass to [`cs_weights_refine`](@ref) as `h1`. A method that passes its `kwargs...` to [`variance_series`](@ref) must name `h1`:

```julia
function PortfolioOptimisers.cs_weights_refine(alg::MyWeights, W0, eps, ve, mask;
                                               h1 = nothing, kwargs...)
    V = PortfolioOptimisers.variance_series(ve, eps; dims = 1, kwargs...)
    return my_weights(alg, W0, V, mask, h1)
end
```
