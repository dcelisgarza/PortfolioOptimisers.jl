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
```

## References

```@bibliography
Pages = [@__FILE__]
Canonical = false
```
