```@meta
Description = "Blend, public API of PortfolioOptimisers.jl: BlendResult, Blend, port_opt_view, optimise_once, needs_previous_weights."
```

# Blend

```@docs
BlendResult
Blend
port_opt_view(bl::Blend, i, X::MatNum, args...)
optimise_once(bl::Blend, rd::ReturnsResult)
needs_previous_weights(bl::Blend)
```
