```@meta
Description = "Block diagonal covariance, public API of PortfolioOptimisers.jl: BlockDiagonalCovariance, cov, cor, covariance_blocks, var."
```

# Block diagonal covariance

[`BlockDiagonalCovariance`](@ref) wraps any covariance estimator. It keeps the variances, and it keeps the correlations inside blocks alone.

```@docs
BlockDiagonalCovariance
cov(ce::BlockDiagonalCovariance, X::MatNum; dims::Int = 1, groups::Option{<:AbstractVecOrMat{<:Integer}} = nothing, kwargs...)
cor(ce::BlockDiagonalCovariance, X::MatNum; dims::Int = 1, kwargs...)
covariance_blocks
var(ce::BlockDiagonalCovariance, X::MatNum; dims::Int = 1, groups = nothing, kwargs...)
```
