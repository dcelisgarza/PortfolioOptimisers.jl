```@meta
Description = "Regime adjusted exp weighted variance, public API of PortfolioOptimisers.jl: AbstractRegimeAdjustedMethod, LogRegimeAdjusted, FirstMomentRegimeAdjusted, …"
```

# Regime adjusted exp weighted variance

## Types

```@docs
AbstractRegimeAdjustedMethod
LogRegimeAdjusted
FirstMomentRegimeAdjusted
RootMeanSquaredAdjusted
RegimeAdjustedExpWeightedVariance
```

## Functions

```@docs
regime_multiplier
get_regime_state(::RootMeanSquaredAdjusted, z2_valid::VecNum, ::Any)
get_regime_state(method::FirstMomentRegimeAdjusted, z2_valid::VecNum, ::Any)
get_regime_state(method::LogRegimeAdjusted, z2_valid::VecNum, min_val::Number = sqrt(eps(eltype(z2_valid))))
regime_bias_table
var(ce::RegimeAdjustedExpWeightedVariance, X::MatNum; dims::Int = 1, emsk::Option{<:AbstractMatrix{<:Bool}} = nothing, amsk::Option{<:AbstractMatrix{<:Bool}} = nothing, kwargs...)
var(ce::RegimeAdjustedExpWeightedVariance, X::MatNum, pnl::Option{<:AssetPanel}; dims::Int = 1, kwargs...)
partial_fit!(ce::RegimeAdjustedExpWeightedVariance, X::MatNum; dims::Int = 1, emsk::Option{<:AbstractMatrix{<:Bool}} = nothing, amsk::Option{<:AbstractMatrix{<:Bool}} = nothing, kwargs...)
partial_fit!(ce::RegimeAdjustedExpWeightedVariance, x::VecNum; emsk::Option{<:AbstractVector{<:Bool}} = nothing, amsk::Option{<:AbstractVector{<:Bool}} = nothing, kwargs...)
var(ce::RegimeAdjustedExpWeightedVariance, state::RegimeAdjustedVarianceState; kwargs...)
var(ce::RegimeAdjustedExpWeightedVariance; kwargs...)
std(ce::RegimeAdjustedExpWeightedVariance, X::MatNum; dims::Int = 1, emsk::Option{<:AbstractMatrix{<:Bool}} = nothing, amsk::Option{<:AbstractMatrix{<:Bool}} = nothing, kwargs...)
std(ce::RegimeAdjustedExpWeightedVariance, state::RegimeAdjustedVarianceState; kwargs...)
std(ce::RegimeAdjustedExpWeightedVariance; kwargs...)
merge_states(a::RegimeAdjustedVarianceState, b::RegimeAdjustedVarianceState)
```

## References

```@bibliography
Pages = [@__FILE__]
Canonical = false
```
