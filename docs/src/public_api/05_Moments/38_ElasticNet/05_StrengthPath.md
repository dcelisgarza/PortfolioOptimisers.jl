```@meta
Description = "Strength path, public API of PortfolioOptimisers.jl: strength_path, elastic_net_knots."
```

# Strength path

[`strength_path`](@ref) returns the fit of a [`Lasso`](@ref) at each strength where a coefficient becomes zero or leaves zero. The fits between two of these strengths are linear in the strength, so the result holds the whole path without a grid.

```@docs
strength_path
PortfolioOptimisers.elastic_net_knots
```

## References

```@bibliography
Pages = [@__FILE__]
Canonical = false
```
