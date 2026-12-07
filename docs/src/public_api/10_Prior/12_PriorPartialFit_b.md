```@meta
Description = "Prior partial fit (b), public API of PortfolioOptimisers.jl: partial_fit!, prior."
```

# Prior partial fit (b)

```@docs
PortfolioOptimisers.partial_fit!(pe::EmpiricalPrior, X::PortfolioOptimisers.VecNum_MatNum, F::PortfolioOptimisers.Option{<:PortfolioOptimisers.VecNum_MatNum} = nothing; kwargs...)
prior(pe::EmpiricalPrior; kwargs...)
PortfolioOptimisers.partial_fit!(pe::BlackLittermanPrior, X::PortfolioOptimisers.VecNum_MatNum, F::PortfolioOptimisers.Option{<:PortfolioOptimisers.VecNum_MatNum} = nothing; kwargs...)
prior(pe::BlackLittermanPrior; strict::Bool = false, kwargs...)
```
