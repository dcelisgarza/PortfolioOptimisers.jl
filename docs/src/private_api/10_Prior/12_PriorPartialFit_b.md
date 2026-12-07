```@meta
Description = "Prior partial fit (b), private API of PortfolioOptimisers.jl: empirical_partial_fit!, fold_prior_step, empirical_prior, assert_carry_covers_an_asset, fold_coverage, update_online_estimator."
```

# Prior partial fit (b): private API

```@docs
PortfolioOptimisers.empirical_partial_fit!
PortfolioOptimisers.fold_prior_step(pe::EmpiricalPrior, rd::ReturnsResult, gaps::PortfolioOptimisers.Option{<:AbstractVector{Bool}})
PortfolioOptimisers.empirical_prior(pe::EmpiricalPrior, state::PortfolioOptimisers.Option{<:PortfolioOptimisers.AbstractPartialFitState}, horizon::PortfolioOptimisers.Option{<:Number}; kwargs...)
PortfolioOptimisers.assert_carry_covers_an_asset
PortfolioOptimisers.fold_coverage
PortfolioOptimisers.update_online_estimator(pe::Union{HighOrderPriorEstimator, BlackLittermanPrior})
```
