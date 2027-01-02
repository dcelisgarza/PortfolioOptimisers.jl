```@meta
Description = "Exp weighted variance, public API of PortfolioOptimisers.jl: ExpWeightedVariance, var, std, partial_fit!, merge_states, port_opt_view."
```

# Exp weighted variance

## Types

```@docs
ExpWeightedVariance
```

## Functions

```@docs
var(ce::ExpWeightedVariance, X::MatNum; dims::Int = 1, amsk::Option{<:AbstractMatrix{<:Bool}} = nothing, kwargs...)
std(ce::ExpWeightedVariance, X::MatNum; dims::Int = 1, amsk::Option{<:AbstractMatrix{<:Bool}} = nothing, kwargs...)
var(ce::ExpWeightedVariance, X::MatNum, pnl::Option{<:AssetPanel}; dims::Int = 1, kwargs...)
std(ce::ExpWeightedVariance, X::MatNum, pnl::Option{<:AssetPanel}; dims::Int = 1, kwargs...)
partial_fit!(ce::ExpWeightedVariance, X::MatNum; dims::Int = 1, amsk::Option{<:AbstractMatrix{<:Bool}} = nothing, kwargs...)
partial_fit!(ce::ExpWeightedVariance, x::VecNum; amsk::Option{<:AbstractVector{<:Bool}} = nothing, kwargs...)
var(ce::ExpWeightedVariance, state::ExpWeightedVarianceState; kwargs...)
var(ce::ExpWeightedVariance; kwargs...)
std(ce::ExpWeightedVariance, state::ExpWeightedVarianceState; kwargs...)
std(ce::ExpWeightedVariance; kwargs...)
merge_states(a::ExpWeightedVarianceState, b::ExpWeightedVarianceState)
port_opt_view(x::ExpWeightedVarianceState, i, args...)
```
