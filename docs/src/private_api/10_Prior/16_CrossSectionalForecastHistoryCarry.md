```@meta
Description = "Cross-Sectional Forecast History Carry, private API of PortfolioOptimisers.jl: cross_sectional_forecast_refits, cross_sectional_carries_history, …"
```

# [Cross-Sectional Forecast History Carry: private API](@id private-api-cross-sectional-forecast-history-carry)

The carry fold of a [`CrossSectionalFactorPrior`](@ref) carries the return forecast history when a slot of the prior reads it. The functions below decide when the state carries the history, bring it up to the fitted observations at each step, and give it to the slots. The fifth function brings the standardised idiosyncratic returns, which the call with no data reads, up to the fitted observations by the same rule, and the sixth brings the input of the idiosyncratic correlation up with them.
The next two give the rows and the assets that a covariance estimator reads from the standardised returns with no fill. The two after them fit a pair that the assets leave out, under the scatter completion rule of the prior. The fifth gives the idiosyncratic covariance from the covariance of those rows. The batch fit and the carry fold share all three. The next functions carry a return forecast that computes its history one observation at a time: its returns data over a set of panel rows, its Descriptor scores, its rows, and the rows that a step hands it. The last two bring every output that reads the fit up to the fitted observations.

```@docs
PortfolioOptimisers.cross_sectional_forecast_refits
PortfolioOptimisers.cross_sectional_carries_history
PortfolioOptimisers.cross_sectional_forecast_history
PortfolioOptimisers.cross_sectional_carry_history
PortfolioOptimisers.cross_sectional_carry_standardised
PortfolioOptimisers.cross_sectional_carry_correlation
PortfolioOptimisers.cross_sectional_correlation_rows
PortfolioOptimisers.cross_sectional_scatter_assets
PortfolioOptimisers.cross_sectional_core_rows
PortfolioOptimisers.cross_sectional_pair_correlation
PortfolioOptimisers.WarnFlagLogger
PortfolioOptimisers.cross_sectional_thresholded_covariance
PortfolioOptimisers.cross_sectional_forecast_window
PortfolioOptimisers.cross_sectional_carry_scores
PortfolioOptimisers.cross_sectional_carry_forecast
PortfolioOptimisers.cross_sectional_forecast_rows
PortfolioOptimisers.cross_sectional_forecast_lead
PortfolioOptimisers.cross_sectional_carry_outputs
PortfolioOptimisers.cross_sectional_carry_forecast_returns
```
