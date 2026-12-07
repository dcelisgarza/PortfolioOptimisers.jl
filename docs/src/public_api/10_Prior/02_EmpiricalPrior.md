```@meta
Description = "Empirical Prior, public API of PortfolioOptimisers.jl: EmpiricalPrior, prior."
```

# Empirical Prior

```@docs
EmpiricalPrior
prior(pe::EmpiricalPrior, X::MatNum, F::Option{<:MatNum} = nothing, pnl::Option{<:AssetPanel} = nothing; kwargs...)
prior(pe::EmpiricalPrior, X::MatNum, F::Option{<:MatNum}, pnl::Option{<:AssetPanel}, horizon::Nothing; dims::Int = 1, strict::Bool = false, kwargs...)
prior(pe::EmpiricalPrior, X::MatNum, F::Option{<:MatNum}, pnl::Option{<:AssetPanel}, horizon::Number; dims::Int = 1, strict::Bool = false, kwargs...)
```

## References

```@bibliography
Pages = [@__FILE__]
Canonical = false
```
