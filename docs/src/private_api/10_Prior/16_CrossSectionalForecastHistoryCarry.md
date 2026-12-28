```@meta
Description = "Cross-Sectional Forecast History Carry, private API of PortfolioOptimisers.jl: cross_sectional_forecast_refits, cross_sectional_carries_history, …"
```

# [Cross-Sectional Forecast History Carry: private API](@id private-api-cross-sectional-forecast-history-carry)

The carry fold of a [`CrossSectionalFactorPrior`](@ref) carries the return forecast history when a slot of the prior reads it. The functions below decide when the state carries the history, bring it up to the fitted observations at each step, and give it to the slots. The fifth function brings the standardised idiosyncratic returns, which the call with no data reads, up to the fitted observations by the same rule, and the sixth brings the input of the idiosyncratic correlation up with them. The five after it give the variances that this input divides by, in a batch and in a step, the estimator that the prior fits on it, the answer whether the carry fold folds that estimator, and the Known Groups of a block-diagonal estimator.
The next three give the rows and the assets that a covariance estimator reads from the standardised returns with no fill, and the number of kept rows at which an asset must be finite. The two after them fit a pair that the assets leave out, under the scatter completion rule of the prior. The next one gives the cause when the estimator cannot fit those rows, and the one after it reads a floor of the prior over a set. The next three give the idiosyncratic covariance: the whole step, the rule of the estimator of the prior on the covariance of those rows, and the scale of the published variances. The last one of this group refuses an estimator that the prior cannot fit. The batch fit and the carry fold share them all. The next functions carry a return forecast that computes its history one observation at a time: its returns data over a set of panel rows, its Descriptor scores, its rows, and the rows that a step hands it. The last two bring every output that reads the fit up to the fitted observations.

```@docs
PortfolioOptimisers.cross_sectional_forecast_refits
PortfolioOptimisers.cross_sectional_carries_history
PortfolioOptimisers.cross_sectional_forecast_history
PortfolioOptimisers.cross_sectional_carry_history
PortfolioOptimisers.cross_sectional_carry_standardised
PortfolioOptimisers.cross_sectional_carry_correlation
PortfolioOptimisers.standardises_in_warmup
PortfolioOptimisers.cross_sectional_variance_history
PortfolioOptimisers.cross_sectional_fold_variance
PortfolioOptimisers.cross_sectional_scatter_estimator
PortfolioOptimisers.cross_sectional_correlation_folds
PortfolioOptimisers.cross_sectional_known_groups
PortfolioOptimisers.cross_sectional_correlation_rows
PortfolioOptimisers.cross_sectional_scatter_assets
PortfolioOptimisers.cross_sectional_core_rows
PortfolioOptimisers.WarnFlagLogger
PortfolioOptimisers.cross_sectional_scatter_message
PortfolioOptimisers.cross_sectional_least_count
PortfolioOptimisers.cross_sectional_idiosyncratic_covariance
PortfolioOptimisers.cross_sectional_structured_covariance
PortfolioOptimisers.cross_sectional_rescaled_covariance
PortfolioOptimisers.assert_idiosyncratic_slot
PortfolioOptimisers.cross_sectional_forecast_window
PortfolioOptimisers.cross_sectional_carry_scores
PortfolioOptimisers.cross_sectional_carry_forecast
PortfolioOptimisers.cross_sectional_forecast_rows
PortfolioOptimisers.cross_sectional_forecast_lead
PortfolioOptimisers.cross_sectional_carry_outputs
PortfolioOptimisers.cross_sectional_carry_forecast_returns
```
