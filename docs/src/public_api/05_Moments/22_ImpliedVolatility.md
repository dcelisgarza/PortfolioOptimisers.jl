```@meta
Description = "Implied Volatility, public API of PortfolioOptimisers.jl: AbstractImpliedVolatilityAlgorithm, ImpliedVolatilityRegression, ImpliedVolatilityPremium, …"
```

# Implied Volatility

```@docs
AbstractImpliedVolatilityAlgorithm
ImpliedVolatilityRegression
ImpliedVolatilityPremium
ImpliedVolatility
predict_realised_vols(::ImpliedVolatilityPremium, iv::MatNum, ::Any, ivpa::Nothing)
predict_realised_vols(::ImpliedVolatilityPremium, iv::MatNum, ::Any, ivpa::Num_VecNum)
predict_realised_vols(alg::ImpliedVolatilityRegression, iv::MatNum, X::MatNum, ::Any)
cov(ce::ImpliedVolatility, X::MatNum; dims::Int = 1, mean = nothing, iv::Option{<:MatNum} = nothing, ivpa::Option{<:Num_VecNum} = nothing, kwargs...)
cor(ce::ImpliedVolatility, X::MatNum; dims::Int = 1, mean = nothing, iv::Option{<:MatNum} = nothing, ivpa::Option{<:Num_VecNum} = nothing, kwargs...)
cov(ce::ImpliedVolatility, X::MatNum, pnl::Option{<:AssetPanel}; dims::Int = 1, mean = nothing, iv::Option{<:MatNum} = nothing, ivpa::Option{<:Num_VecNum} = nothing, kwargs...)
```

## References

```@bibliography
Pages = [@__FILE__]
Canonical = false
```
