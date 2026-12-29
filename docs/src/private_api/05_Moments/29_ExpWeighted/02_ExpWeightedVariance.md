```@meta
Description = "Exp weighted variance, private API of PortfolioOptimisers.jl: ExpWeightedVarianceState, process_observation!, exp_weighted_pass!, exp_weighted_moment, …"
```

# Exp weighted variance: private API

## Types

```@docs
ExpWeightedVarianceState
```

## Functions

```@docs
process_observation!(cache::ExpWeightedVarianceState, ce::ExpWeightedVariance, X::VecNum, amsk::Option{<:AbstractVector{<:Bool}})
exp_weighted_pass!(f, est::ExpWeightedVariance, X::MatNum, dims::Int, amsk::Option{<:AbstractMatrix{<:Bool}}, state::Option{<:ExpWeightedVarianceState} = nothing)
exp_weighted_moment(cache::ExpWeightedVarianceState, est::ExpWeightedVariance, min_obs::Integer = resolve_value(est.min_obs, est.decay))
variance_series(ce::ExpWeightedVariance, X::MatNum; dims::Int = 1, amsk::Option{<:AbstractMatrix{<:Bool}} = nothing, kwargs...)
variance_series(ce::ExpWeightedVariance, X::MatNum, pnl::Option{<:AssetPanel}; dims::Int = 1, kwargs...)
Base.copy(x::PortfolioOptimisers.ExpWeightedVarianceState)
exp_weighted_kish_count
```
