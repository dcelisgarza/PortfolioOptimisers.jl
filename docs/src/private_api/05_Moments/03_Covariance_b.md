```@meta
Description = "Covariance (b), private API of PortfolioOptimisers.jl: CovarianceState, Base.copy, covariance_state_seed, covariance_step!, coverage_covariance_step!, …"
```

# Covariance (b): private API

## Incremental fit

The full-moment sample covariance can also take the observations one at a time. Both estimators use one state type, because they update the same three quantities: the observation count, the mean, and the sum of the outer products of the deviations from the mean. [`partial_fit!`](@ref) returns a new estimator whose `cache` field holds that state, and `cov(ce)` computes the estimate from it, with no data.

```@docs
CovarianceState
Base.copy(x::CovarianceState)
covariance_state_seed
PortfolioOptimisers.covariance_step!
PortfolioOptimisers.coverage_covariance_step!
PortfolioOptimisers.coverage_pair_step!
PortfolioOptimisers.coverage_pair_spare_step!
PortfolioOptimisers.assert_pair_sizes
PortfolioOptimisers.copy_column!
PortfolioOptimisers.coverage_centre_column!
PortfolioOptimisers.coverage_product_column!
PortfolioOptimisers.spare_covariance_step
PortfolioOptimisers.spare_squares
PortfolioOptimisers.fold_spare(ce::Union{GeneralCovariance{<:Any, <:Any, <:CovarianceState}, Covariance{<:Any, <:Any, <:FullDeviation, <:Any, <:Any, <:Any, <:CovarianceState}}, spare, X::PortfolioOptimisers.MatNum)
partial_fit_corrected(ce::StatsBase.SimpleCovariance)
partial_fit_corrected(ce::GeneralCovariance)
partial_fit_corrected(ce::Covariance{<:Any, <:Any, <:FullDeviation})
partial_fit_corrected(ce::StatsBase.CovarianceEstimator)
welford_folds
```

## Available-case fit

The methods below read the estimate from a state. With a [`CoveragePolicy`](@ref), each pair of assets has its own count. The `pair_variance` rule of the policy then names the variances that normalise the pair. Under the default rule, the state holds the squares of each asset over the observations that it shares with each other asset.

```@docs
PortfolioOptimisers.coverage_covariance(ce::Union{GeneralCovariance, Covariance{<:Any, <:Any, <:FullDeviation}}, ::Nothing, state::CovarianceState)
PortfolioOptimisers.coverage_covariance(ce::Covariance{<:Any, <:Any, <:FullDeviation}, cvg::CoveragePolicy, state::CovarianceState)
PortfolioOptimisers.coverage_policy
PortfolioOptimisers.coverage_pair_covariance
PortfolioOptimisers.coverage_shared_step!
PortfolioOptimisers.coverage_shared_spare_step!
PortfolioOptimisers.coverage_square_column!
PortfolioOptimisers.coverage_merge_shared
PortfolioOptimisers.own_row_entries!
PortfolioOptimisers.own_row_estimator
```
