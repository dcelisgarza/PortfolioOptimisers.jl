```@meta
Description = "Base robust covariance, public API of PortfolioOptimisers.jl: AbstractRobustCovarianceEstimator, RobustCovarianceResult, ExactFitHyperplane, cov, cor, …"
```

# Base robust covariance

```@docs
AbstractRobustCovarianceEstimator
RobustCovarianceResult
ExactFitHyperplane
cov(ce::AbstractRobustCovarianceEstimator, X::MatNum; dims::Int = 1, mean = nothing, kwargs...)
cor(ce::AbstractRobustCovarianceEstimator, X::MatNum; dims::Int = 1, mean = nothing, kwargs...)
PortfolioOptimisers.needs_general_position
PortfolioOptimisers.centre_in_affine_hull
PortfolioOptimisers.robust_fit_keywords
```
