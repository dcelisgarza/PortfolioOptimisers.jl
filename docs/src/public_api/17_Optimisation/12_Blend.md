```@meta
Description = "Blend, public API of PortfolioOptimisers.jl: BlendResult, Blend, port_opt_view, _optimise, needs_previous_weights, partial_fit!."
```

# Blend

```@docs
BlendResult
Blend
port_opt_view(bl::Blend, i, X::MatNum, args...)
_optimise(bl::Blend, rd::ReturnsResult)
needs_previous_weights(bl::Blend)
partial_fit!(::Blend, ::ReturnsResult)
```
