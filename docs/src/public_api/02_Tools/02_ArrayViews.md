```@meta
Description = "Array views, public API of PortfolioOptimisers.jl: port_opt_view, InvestableIndex, SurvivorIndex, selection_index, inner_index, member_index, …"
```

# Array views

## View functions

[`NestedClustered`](@ref) runs one inner optimisation for each cluster of assets, so it needs each estimator, constraint and result restricted to the assets of that cluster. `port_opt_view` restricts an object to a subset of the assets. `obs_weights_view` restricts it to a subset of the observations.

The entry of a fit gives its views an [`InvestableIndex`](@ref), which also holds the mask of the assets that the fit can trade, so a method of `port_opt_view` that charges the sale of an asset that left can dispatch on it. A meta-optimiser gives its inner heads the index of [`inner_index`](@ref), so they read no departure of their parent. The cut of a [`Pipeline`](@ref) gives a [`SurvivorIndex`](@ref), so a method can tell a selection step from a cluster. The index also holds the assets that the step left out. A [`Blend`](@ref) gives them to its members through [`member_index`](@ref), and an inner head gets none of them.

```@docs
port_opt_view(x, i, args...)
port_opt_view(x::AbstractVector{<:Union{Nothing, AbstractEstimator, AbstractAlgorithm, AbstractResult}}, i, args...; kwargs...)
InvestableIndex
SurvivorIndex
selection_index
inner_index
member_index
obs_weights_view(x, ::Any)
obs_weights_view(x::AbstractVector{<:Union{Nothing, AbstractEstimator, AbstractAlgorithm, AbstractResult}}, i)
```
