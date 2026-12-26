```@meta
Description = "Abstract covariance variance, public API of PortfolioOptimisers.jl: var, std, cov, cor, effective_observation_count, reads_active_mask, restarts_history, …"
```

# Abstract covariance variance

```@docs
var(ce::AbstractCovarianceEstimator, X::MatNum; dims::Int = 1, kwargs...)
std(ce::AbstractCovarianceEstimator, X::MatNum; dims::Int = 1, kwargs...)
cov(ve::AbstractVarianceEstimator, X::MatNum; dims::Int = 1, kwargs...)
cor(ve::AbstractVarianceEstimator, X::MatNum; dims::Int = 1, kwargs...)
std(ve::AbstractVarianceEstimator, X::MatNum; dims::Int = 1, kwargs...)
cov(ce::AbstractCovarianceEstimator; kwargs...)
effective_observation_count
PortfolioOptimisers.reads_active_mask
PortfolioOptimisers.restarts_history
PortfolioOptimisers.fit_rows_message
```

## References

```@bibliography
Pages = [@__FILE__]
Canonical = false
```
