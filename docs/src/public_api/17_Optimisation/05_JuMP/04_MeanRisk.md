```@meta
Description = "Mean Risk, public API of PortfolioOptimisers.jl: MeanRiskResult, MeanRisk, factory, port_opt_view, optimise_once, needs_previous_weights."
```

# Mean Risk

```@docs
MeanRiskResult
MeanRisk
factory(res::MeanRiskResult, fb::Option{<:OptE_Opt_FbChain})
factory(mr::MeanRisk, w::AbstractVector)
port_opt_view(mr::MeanRisk, i, X::MatNum, args...)
optimise_once(mr::MeanRisk, rd::Option{<:ReturnsResult} = nothing)
needs_previous_weights(opt::MeanRisk)
```

## References

```@bibliography
Pages = [@__FILE__]
Canonical = false
```
