```@meta
Description = "Investable universe, public API of PortfolioOptimisers.jl: optimise, optimise_once, port_opt_view."
```

# Investable universe

```@docs
optimise(opt::AbstractOptimisationResult, args...; kwargs...)
optimise(opt::AbstractPortfolioOptimiser, args...; kwargs...)
optimise_once
optimise(td::TD_OptE_Opt, args...; kwargs...)
port_opt_view(opt::AbstractOptimisationEstimator, ::Any, args...)
port_opt_view(res::AbstractOptimisationResult, ::Colon, args...)
```
