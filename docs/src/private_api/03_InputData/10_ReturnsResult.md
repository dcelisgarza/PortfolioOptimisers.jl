```@meta
Description = "Returns result, private API of PortfolioOptimisers.jl: Prices_RR, check_names_and_returns_matrix, check_exogenous_series, observation_count, …"
```

# Returns result: private API

## Types

```@docs
Prices_RR
```

## Functions

```@docs
check_names_and_returns_matrix
check_exogenous_series
PortfolioOptimisers.observation_count(X::Option{<:MatNum}, F::Option{<:MatNum})
PortfolioOptimisers.implied_volatility_kwargs
PortfolioOptimisers.assert_asset_panel_supplied
PortfolioOptimisers.consumer_returns
PortfolioOptimisers.consumer_asset_names
PortfolioOptimisers.consumer_graphs
PortfolioOptimisers.shared_series_rows
PortfolioOptimisers.shared_benchmark
PortfolioOptimisers.shared_series_complete
PortfolioOptimisers.shared_row_finite
PortfolioOptimisers.shared_series_length
PortfolioOptimisers.shared_series_view
PortfolioOptimisers.shared_series_cut
PortfolioOptimisers.assert_shared_series_rows
PortfolioOptimisers.shared_series_kept
PortfolioOptimisers.shared_series_estimator
PortfolioOptimisers.shared_series_fit
PortfolioOptimisers.shared_series_gaps
PortfolioOptimisers.shared_series_step
PortfolioOptimisers.benchmark_estimation_mask
```
