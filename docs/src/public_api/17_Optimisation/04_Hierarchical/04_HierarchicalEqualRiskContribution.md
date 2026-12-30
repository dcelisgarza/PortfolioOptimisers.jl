```@meta
Description = "Hierarchical Equal Risk Contribution, public API of PortfolioOptimisers.jl: HierarchicalEqualRiskContribution, factory, port_opt_view, optimise_once, …"
```

# Hierarchical Equal Risk Contribution

```@docs
HierarchicalEqualRiskContribution
factory(hec::HierarchicalEqualRiskContribution, w::AbstractVector)
port_opt_view(hec::HierarchicalEqualRiskContribution, i, X::MatNum, args...)
optimise_once(hec::HierarchicalEqualRiskContribution, rd::Option{<:ReturnsResult} = nothing)
needs_previous_weights(opt::HierarchicalEqualRiskContribution)
```

## References

```@bibliography
Pages = [@__FILE__]
Canonical = false
```
