```@meta
Description = "Previous weights, public API of PortfolioOptimisers.jl: PreviousWeights, factory, port_opt_view, optimise_once."
```

# Previous weights

```@docs
PreviousWeights
factory(pw::PreviousWeights, w::VecNum)
port_opt_view(pw::PreviousWeights, i::PortfolioOptimisers.SurvivorIndex, args...)
optimise_once(pw::PreviousWeights, rd::Option{<:ReturnsResult} = nothing; kwargs...)
```
