```@meta
Description = "Base robust covariance, public API of PortfolioOptimisers.jl: AbstractRobustCovarianceEstimator, RobustCovarianceResult, cov, cor, needs_general_position, …"
```

# Base robust covariance

```@docs
AbstractRobustCovarianceEstimator
RobustCovarianceResult
cov(ce::AbstractRobustCovarianceEstimator, X::MatNum; dims::Int = 1, mean = nothing, kwargs...)
cor(ce::AbstractRobustCovarianceEstimator, X::MatNum; dims::Int = 1, mean = nothing, kwargs...)
PortfolioOptimisers.needs_general_position
PortfolioOptimisers.centre_in_affine_hull
```
