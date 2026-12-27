```@meta
Description = "The scenarios of a CrossSectionalFactorPrior are finite at every investable asset, and expected_risk names a gap in the scenarios of a prior result."
```

# [The scenarios of a late listing are complete](@id migration-next-residual-fill)

An asset can list inside the window of a [`CrossSectionalFactorPrior`](@ref), or leave and come back. Before, its scenarios in `pr.X` were `NaN` at the observations at which it was not listed, although the prior gave it a mean and a variance. An asset view of an [`EntropyPoolingPrior`](@ref) raised a `DomainError`, a solve with [`ConditionalValueatRisk`](@ref) failed, and `expected_risk` gave `NaN` or a finite wrong number. Now every asset with a finite mean and variance has finite scenarios.

A scenario is the factor part plus a standardised residual at the latest volatility of the asset. The factor part is known before the listing, and the new field `residual_fill` states the residual:

| Rule | The missing standardised residual is |
| --- | --- |
| [`MeanResidualFill`](@ref), the default | the mean of the standardised residuals of the other assets at that observation |
| [`ZeroResidualFill`](@ref) | zero, so the scenario is the factor part alone |

```julia
CrossSectionalFactorPrior(; residual_fill = ZeroResidualFill(), kwargs...)
```

The factor returns can have a gap too. The factor prior can state no moments for a factor and keep the gaps of its returns. Before, such a gap made the scenarios of that observation `NaN` for every asset, also for an asset with a loading of zero on the factor. Now the gap reaches only the assets that load on the factor. An asset with a loading of zero on it has finite scenarios. An asset that loads on it keeps its `NaN` at the gap, and the prior gives it no variance, so it is not investable.

**These results move, for a panel with an asset that lists late or comes back, or with a factor that has a gap and no moments.** On any other panel, no result moves.

- `pr.X` holds a number at each cell that was `NaN` at an investable asset. No cell that was finite changes, and neither do `mu` and the factor block.
- `sigma` does not change, with one exception. The matrix processing `mp` of the prior gets the scenarios, and a [`LoGo`](@ref) under a [`VariationOfInformationDistance`](@ref) reads their values. `sigma` can then differ, or a fit that failed now gives a result.
- With a factor gap, a solve or a risk measure that gave `NaN` or failed because of it now gives a number.
- A risk measure of the scenarios reads the full sample. On a panel of 40 assets, of which two have 61 and 42 such rows out of 249, equal weights moved so:

| Measure | Before | Now |
| --- | --- | --- |
| [`ValueatRisk`](@ref) | 0.009807 | 0.011375 |
| [`ConditionalValueatRisk`](@ref) | 0.011825 | 0.013981 |
| [`ValueatRiskRange`](@ref) | 0.020247 | 0.022332 |
| [`ConditionalValueatRiskRange`](@ref) and [`GenericValueatRiskRange`](@ref) | 0.025087 | 0.028118 |
| [`RiskRatio`](@ref) and [`NonOptimisationRiskRatio`](@ref) | 0.004768 | 0.004033 |

- `risk_contribution` moves for the same measures. Most other measures of the scenarios were `NaN`, and are now a number.
- A solve that failed on such a panel now gives weights. A hierarchical optimiser that clusters on the scenarios of the prior now holds the asset. Before, it left the asset out.

**The prior takes one more positional argument, and this is a breaking change for its positional constructor.** `residual_fill` comes after `l1mask`, so the constructor takes 35 arguments and not 34. The keyword constructor keeps every call.

**The factor co-moments of a [`HighOrderFactorPriorEstimator`](@ref) read no keyword of the assets.** `iv` and `ivpa` describe the assets. Before, a mean of `ske` or `kte` that reads an [`ImpliedVolatility`](@ref) took them for the factors when the sizes agreed. Now such a fit raises an `IsNothingError`, also when you gave the implied volatilities of the factors.

**A value-level verb names a gap in the scenarios of a prior result.** A prior result that you build by hand can still hold a `NaN` at an asset with a finite mean and variance. Before, `expected_risk(r, w, pr)` read it, and gave `NaN` or a finite wrong number. Now the verb sets the gap to zero, as it does for a [`ReturnsResult`](@ref). It names the asset in a warning when the weights hold it, and it raises an `ArgumentError` under `strict = true`. The verbs are [`expected_risk`](@ref), [`risk_contribution`](@ref), [`risk_gradient`](@ref), [`factor_risk_contribution`](@ref), [`expected_return`](@ref), [`expected_ratio`](@ref), [`expected_risk_ret_ratio`](@ref), [`expected_sric`](@ref) and [`expected_risk_ret_sric`](@ref), and the plots that read a prior result. [`plot_efficient_frontier`](@ref) takes `strict` with a vector of results and a [`ReturnsResult`](@ref) too.
