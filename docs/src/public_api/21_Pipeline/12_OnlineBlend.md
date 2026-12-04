```@meta
Description = "Online Blend, public API of PortfolioOptimisers.jl: partial_fit!, optimise."
```

# [Online Blend](@id api-online-blend)

A [`Blend`](@ref) updates incrementally in two ways. By default, [`partial_fit!`](@ref) passes each block of returns to each member, and each member updates by its own rule. `optimise(blend)` with no returns then blends the results of the members over the rows that the blend stored. `Online(blend; max_history)` instead stores the returns alone, and `optimise(blend)` runs a batch fit of the whole blend over them.

```@docs
partial_fit!(bl::Blend{<:Any, <:Any, <:Any, <:Any, <:Any, <:Any, <:Any, <:Any, <:Any, <:Any, <:Any, <:Any, <:PortfolioOptimisers.Option{<:Union{PortfolioOptimisers.ReturnsBufferState, PortfolioOptimisers.PipelineBufferState}}}, rd::ReturnsResult)
optimise(bl::Blend)
```
