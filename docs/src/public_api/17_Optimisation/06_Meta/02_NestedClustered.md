```@meta
Description = "Nested Clustered, public API of PortfolioOptimisers.jl: NestedClusteredResult, NestedClustered, factory, port_opt_view, optimise_once, …"
```

# Nested Clustered

```@docs
NestedClusteredResult
NestedClustered
factory(res::NestedClusteredResult, fb::Option{<:OptE_Opt_FbChain})
factory(nco::NestedClustered, w::AbstractVector)
port_opt_view(nco::NestedClustered, i, X::MatNum, args...)
optimise_once(nco::NestedClustered, rd::Option{<:ReturnsResult})
needs_previous_weights(opt::NestedClustered)
```

## References

```@bibliography
Pages = [@__FILE__]
Canonical = false
```
