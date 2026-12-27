```@meta
Description = "Black-Litterman Prior, public API of PortfolioOptimisers.jl: AbstractConstantViewRule, EqualVarianceConstants, VarianceRatioConstants, …"
```

# Black-Litterman Prior

```@docs
AbstractConstantViewRule
EqualVarianceConstants
VarianceRatioConstants
constant_variance_ratios
BlackLittermanPrior
prior(pe::BlackLittermanPrior, X::MatNum, F::Option{<:MatNum} = nothing, pnl::Option{<:AssetPanel} = nothing; dims::Int = 1, strict::Bool = false, kwargs...)
PortfolioOptimisers.fold_prior_step(pe::BlackLittermanPrior, rd::ReturnsResult, gaps::PortfolioOptimisers.Option{<:AbstractVector{Bool}})
```

## References

```@bibliography
Pages = [@__FILE__]
Canonical = false
```
