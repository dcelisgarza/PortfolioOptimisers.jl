```@meta
Description = "Exp weighted covariance, private API of PortfolioOptimisers.jl: ExpWeightedCovarianceState, warmup_count, process_observation!, exp_weighted_pass!, …"
```

# Exp weighted covariance: private API

## Types

```@docs
ExpWeightedCovarianceState
```

## Functions

```@docs
warmup_count
process_observation!(cache::ExpWeightedCovarianceState, ce::ExpWeightedCovariance, X::VecNum, amsk::Option{<:AbstractVector{<:Bool}})
exp_weighted_pass!(f, est::ExpWeightedCovariance, X::MatNum, dims::Int, amsk::Option{<:AbstractMatrix{<:Bool}}, state::Option{<:ExpWeightedCovarianceState} = nothing)
exp_weighted_moment(cache::ExpWeightedCovarianceState, est::ExpWeightedCovariance)
shared_row_split!
shared_row_step!
shared_row_reset!
shared_row_scale!
pair_diagonal
pair_weighted_block
pair_covariance
restore_psd!
regime_adjusted_correlation
gap_fill_value(::ExpWeightedCovariance)
variance_series(ce::ExpWeightedCovariance, X::MatNum; dims::Int = 1, amsk::Option{<:AbstractMatrix{<:Bool}} = nothing, kwargs...)
variance_series(ce::ExpWeightedCovariance, X::MatNum, pnl::Option{<:AssetPanel}; dims::Int = 1, kwargs...)
Base.copy(x::PortfolioOptimisers.ExpWeightedCovarianceState)
PortfolioOptimisers.observation_count(state::PortfolioOptimisers.ExpWeightedCovarianceState)
exp_weighted_covariance_count
PortfolioOptimisers.exp_weighted_observation_law
```
