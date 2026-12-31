```@meta
Description = "Non-Optimisation Risk Measures, public API of PortfolioOptimisers.jl: MeanReturn, MeanReturnRiskRatio, ThirdCentralMoment, port_opt_view, factory, …"
```

# Non-Optimisation Risk Measures

```@docs
MeanReturn
MeanReturnRiskRatio
ThirdCentralMoment
port_opt_view(r::MeanReturn, ::Any, args...)
factory(r::MeanReturnRiskRatio, args...; kwargs...)
factory(r::MeanReturnRiskRatio, w::VecNum)
factory(r::ThirdCentralMoment, pr::AbstractPriorResult, args...; kwargs...)
port_opt_view(r::ThirdCentralMoment, i, args...)
needs_previous_weights(r::MeanReturnRiskRatio)
supports_precomputed_returns(r::MeanReturnRiskRatio)
supports_precomputed_returns(r::ThirdCentralMoment)
bigger_is_better(::ThirdCentralMoment)
```

## References

```@bibliography
Pages = [@__FILE__]
Canonical = false
```
