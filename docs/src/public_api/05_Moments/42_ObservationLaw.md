```@meta
Description = "Observation law, public API of PortfolioOptimisers.jl: observation_law."
```

# Observation law

[`effective_observation_count`](@ref) gives one number for the weights of a sample. A denoiser that reads the spectrum of a weighted sample needs the weights themselves, and `observation_law` gives them.

```@docs
PortfolioOptimisers.observation_law
```
