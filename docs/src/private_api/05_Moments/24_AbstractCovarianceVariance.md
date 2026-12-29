```@meta
Description = "Abstract covariance variance, private API of PortfolioOptimisers.jl: VarianceCount, covariance_and_location, variance_series, variance_count, …"
```

# Abstract covariance variance: private API

## Types

```@docs
VarianceCount
```

## Functions

```@docs
PortfolioOptimisers.covariance_and_location
variance_series(ce::AbstractCovarianceEstimator, X::MatNum; dims::Int = 1, kwargs...)
variance_count
PortfolioOptimisers.fields_rows_message
PortfolioOptimisers.leaf_rows_message
PortfolioOptimisers.covered_asset_count
```
