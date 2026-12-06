```@meta
Description = "Blend members, public API of PortfolioOptimisers.jl: pipe_reads."
```

# Blend members

A [`Blend`](@ref) is also a [`Pipeline`](@ref) step. Before it blends, the step fits each member that is a pipeline on the data of the call, so it reads the `prices` slot when a member starts from prices. [`pipe_reads`](@ref) states the slots that the step reads. The [private page](@ref private-api-blend-members) documents the functions that fit the members.

```@docs
pipe_reads(bl::Blend)
```
