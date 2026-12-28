```@meta
Description = "Correlation covariance, public API of PortfolioOptimisers.jl: CorrelationCovariance, cov, cor."
```

# Correlation covariance

```@docs
CorrelationCovariance
cov(ce::CorrelationCovariance, X::MatNum; dims::Int = 1, kwargs...)
cor(ce::CorrelationCovariance, X::MatNum; dims::Int = 1, kwargs...)
cov(ce::CorrelationCovariance, X::MatNum, pnl::Option{<:AssetPanel}; dims::Int = 1, kwargs...)
```
