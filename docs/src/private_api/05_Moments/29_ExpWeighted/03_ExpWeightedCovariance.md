```@meta
Description = "Exp weighted covariance, private API of PortfolioOptimisers.jl: ExpWeightedCovarianceState, process_observation!, exp_weighted_pass!, exp_weighted_moment, …"
```

# Exp weighted covariance: private API

## Types

```@docs
ExpWeightedCovarianceState
```

## Functions

```@docs
process_observation!(cache::ExpWeightedCovarianceState, ce::ExpWeightedCovariance, X::VecNum, active_mask::Option{<:AbstractVector{<:Bool}})
exp_weighted_pass!(f, est::ExpWeightedCovariance, X::MatNum, dims::Int, active_mask::Option{<:AbstractMatrix{<:Bool}}, state::Option{<:ExpWeightedCovarianceState} = nothing)
exp_weighted_moment(cache::ExpWeightedCovarianceState, est::ExpWeightedCovariance)
shared_row_split!
shared_row_step!
shared_row_reset!
shared_row_scale!
pair_diagonal
pair_weighted_block
shared_row_variance
pair_covariance
restore_psd!
regime_adjusted_correlation
gap_fill_value(::ExpWeightedCovariance)
variance_series(ce::ExpWeightedCovariance, X::MatNum; dims::Int = 1, active_mask::Option{<:AbstractMatrix{<:Bool}} = nothing, kwargs...)
variance_series(ce::ExpWeightedCovariance, X::MatNum, pnl::Option{<:AssetPanel}; dims::Int = 1, kwargs...)
Base.copy(x::PortfolioOptimisers.ExpWeightedCovarianceState)
PortfolioOptimisers.observation_count(state::PortfolioOptimisers.ExpWeightedCovarianceState)
exp_weighted_covariance_count
PortfolioOptimisers.exp_weighted_observation_law
```
