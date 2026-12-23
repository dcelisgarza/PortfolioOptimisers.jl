```@meta
Description = "Coordinate descent, public API of PortfolioOptimisers.jl: CoordinateDescent, elastic_net_solve."
```

# Coordinate descent

[`CoordinateDescent`](@ref) solves an [`ElasticNet`](@ref) at one strength. A new algorithm subtypes `AbstractElasticNetAlgorithm` and adds a method of `elastic_net_solve`.

```@docs
CoordinateDescent
PortfolioOptimisers.elastic_net_solve
```

## References

```@bibliography
Pages = [@__FILE__]
Canonical = false
```
