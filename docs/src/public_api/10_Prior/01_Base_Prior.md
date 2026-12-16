```@meta
Description = "Base Prior, public API of PortfolioOptimisers.jl: AbstractPriorEstimator, AbstractPriorResult, AbstractLowOrderPriorEstimator_Asset, …"
```

# Base Prior

```@docs
AbstractPriorEstimator
AbstractPriorResult
AbstractLowOrderPriorEstimator_Asset
AbstractLowOrderPriorEstimator_Factor
AbstractLowOrderPriorEstimator_AssetFactor
AbstractHighOrderPriorEstimator
AbstractHighOrderPriorEstimator_Factor
LowOrderPrior
HighOrderPrior
prior(pe::AbstractPriorEstimator, rd::Option{<:ReturnsResult}; kwargs...)
prior(pr::AbstractPriorResult, args...; kwargs...)
forward_prior
reconstruct_prior
investable_mask
port_opt_view(pr::Union{Nothing, AbstractPriorEstimator}, ::Any, args...)
port_opt_view(pr::LowOrderPrior, rd, args...)
port_opt_view(pr::HighOrderPrior, rd, args...)
```
