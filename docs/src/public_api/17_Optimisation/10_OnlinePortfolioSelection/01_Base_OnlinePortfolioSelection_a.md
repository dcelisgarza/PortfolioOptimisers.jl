```@meta
Description = "Base Online Portfolio Selection (a), public API of PortfolioOptimisers.jl: AbstractOnlinePortfolioSelectionAlgorithm, AbstractProjectionGeometry, …"
```

# Base Online Portfolio Selection (a)

This page has the types that every online portfolio selection rule shares. A rule goes in the `rule` field of `OnlinePortfolioSelection`, and it updates the weights after each observation. The page has the abstract type of every rule, and the projection geometries, the measures of distance in which a rule moves its raw step back into the set of allowed weights. `BoundedAllocationSet` is a set of allowed weights for the `set` field. `ProjectionStep` is the context of one row, which the head passes to the rule.

```@docs
PortfolioOptimisers.AbstractOnlinePortfolioSelectionAlgorithm
PortfolioOptimisers.AbstractProjectionGeometry
EuclideanProjection
EntropicProjection
GramProjection
BoundedAllocationSet
PortfolioOptimisers.resolve_allocation_set
PortfolioOptimisers.project(::PortfolioOptimisers.EuclideanProjection, ::PortfolioOptimisers.BoundedAllocationSet, ::AbstractVector, ::AbstractVector)
PortfolioOptimisers.project(::PortfolioOptimisers.DiagonalProjection, ::PortfolioOptimisers.BoundedAllocationSet, ::AbstractVector, ::AbstractVector)
PortfolioOptimisers.project(::PortfolioOptimisers.TsallisProjection, ::PortfolioOptimisers.BoundedAllocationSet, ::AbstractVector, ::AbstractVector)
PortfolioOptimisers.project(::PortfolioOptimisers.AbstractProjectionGeometry, ::PortfolioOptimisers.ProgrammeAllocationSet, ::AbstractVector, ::AbstractVector, ::Nothing = nothing, ::PortfolioOptimisers.Option{<:PortfolioOptimisers.ProjectionStep} = nothing)
PortfolioOptimisers.ProjectionStep
```

## References

```@bibliography
Pages = [@__FILE__]
Canonical = false
```
