```@meta
Description = "Hierarchical Risk Parity, public API of PortfolioOptimisers.jl: HierarchicalRiskParity, port_opt_view, optimise_once, needs_previous_weights."
```

# Hierarchical Risk Parity

```@docs
HierarchicalRiskParity
port_opt_view(hrp::HierarchicalRiskParity, i, X::MatNum, args...)
optimise_once(hrp::HierarchicalRiskParity{<:Any, <:Any, <:AbstractOptimisationRiskMeasure}, rd::Option{<:ReturnsResult} = nothing)
optimise_once(hrp::HierarchicalRiskParity{<:Any, <:Any, <:VecOptRM}, rd::Option{<:ReturnsResult} = nothing)
needs_previous_weights(opt::HierarchicalRiskParity)
```

## References

```@bibliography
Pages = [@__FILE__]
Canonical = false
```
