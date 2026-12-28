```@meta
Description = "Thresholded covariance, public API of PortfolioOptimisers.jl: ThresholdedCovariance, cov, cor, var, partial_fit!."
```

# Thresholded covariance

[`ThresholdedCovariance`](@ref) wraps any covariance estimator. It keeps the variances, and it keeps each correlation whose size is above a threshold. It writes zero for each other pair, and then repairs the matrix. The default threshold of zero cuts nothing, so the estimator then only repairs.

```@docs
ThresholdedCovariance
cov(ce::ThresholdedCovariance, X::MatNum; dims::Int = 1, kwargs...)
cor(ce::ThresholdedCovariance, X::MatNum; dims::Int = 1, kwargs...)
var(ce::ThresholdedCovariance, X::MatNum; dims::Int = 1, kwargs...)
PortfolioOptimisers.partial_fit!(ce::ThresholdedCovariance{<:Any, <:Any, <:Any, Nothing}, X::MatNum; dims::Int = 1, kwargs...)
```
