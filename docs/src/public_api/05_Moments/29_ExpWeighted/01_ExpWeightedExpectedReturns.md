```@meta
Description = "Exp weighted expected returns, public API of PortfolioOptimisers.jl: ZeroStartDebias, HalfLifeWarmup, ScaledHalfLifeDecay, ExpWeightedExpectedReturns, …"
```

# Exp weighted expected returns

## Types

```@docs
ZeroStartDebias
HalfLifeWarmup
ScaledHalfLifeDecay
ExpWeightedExpectedReturns
```

## Functions

```@docs
zero_start_mean
mean(me::ExpWeightedExpectedReturns, X::MatNum; dims::Int = 1, amsk::Option{<:AbstractMatrix{<:Bool}} = nothing, kwargs...)
mean(me::ExpWeightedExpectedReturns, X::MatNum, pnl::Option{<:AssetPanel}; dims::Int = 1, kwargs...)
partial_fit!(me::ExpWeightedExpectedReturns, X::MatNum; dims::Int = 1, amsk::Option{<:AbstractMatrix{<:Bool}} = nothing, kwargs...)
partial_fit!(me::ExpWeightedExpectedReturns, x::VecNum; amsk::Option{<:AbstractVector{<:Bool}} = nothing, kwargs...)
mean(me::ExpWeightedExpectedReturns, state::ExpWeightedExpectedReturnsState; kwargs...)
mean(me::ExpWeightedExpectedReturns; kwargs...)
merge_states(a::ExpWeightedExpectedReturnsState, b::ExpWeightedExpectedReturnsState)
port_opt_view(x::ExpWeightedExpectedReturnsState, i, args...)
```

## References

```@bibliography
Pages = [@__FILE__]
Canonical = false
```
