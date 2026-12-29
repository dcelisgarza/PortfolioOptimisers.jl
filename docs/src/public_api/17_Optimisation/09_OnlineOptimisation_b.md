```@meta
Description = "Online optimisation (b), public API of PortfolioOptimisers.jl: optimise."
```

# Online optimisation (b)

The page has the `optimise` methods that read an optimiser out of its state. `optimise(opt)` with no returns reads the prior that `partial_fit!` folded, and `optimise(pw)` runs a [`PreviousWeights`](@ref).

```@docs
optimise(opt::PortfolioOptimisers.AbstractPortfolioOptimiser; kwargs...)
optimise(pw::PreviousWeights; kwargs...)
```
