```@meta
Description = "Partial fit, private API of PortfolioOptimisers.jl: assert_partial_fit_state, assert_partial_fit_values, partial_fit_cache, observation_count, …"
```

# Partial fit: private API

```@docs
PortfolioOptimisers.assert_partial_fit_state
PortfolioOptimisers.assert_partial_fit_values
PortfolioOptimisers.partial_fit_cache
PortfolioOptimisers.observation_count(est::Union{PortfolioOptimisers.AbstractEstimator, StatsBase.CovarianceEstimator})
PortfolioOptimisers.shared_series_member_rows
PortfolioOptimisers.fold_rows
PortfolioOptimisers.ArrayLease
PortfolioOptimisers.owns_arrays
PortfolioOptimisers.SpareArrays
PortfolioOptimisers.spare_state
PortfolioOptimisers.spare_as
PortfolioOptimisers.spare_field
PortfolioOptimisers.spare_fields
PortfolioOptimisers.spare_array
PortfolioOptimisers.spare_value
PortfolioOptimisers.spare_states
PortfolioOptimisers.fold_spare(est, spare, X; kwargs...)
```
