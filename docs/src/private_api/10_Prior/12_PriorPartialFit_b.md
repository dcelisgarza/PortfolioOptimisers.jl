```@meta
Description = "Prior partial fit (b), private API of PortfolioOptimisers.jl: fold_prior_step, assert_carry_covers_an_asset, fold_coverage, update_online_estimator."
```

# Prior partial fit (b): private API

```@docs
PortfolioOptimisers.fold_prior_step(pe::EmpiricalPrior, rd::ReturnsResult, gaps::PortfolioOptimisers.Option{<:AbstractVector{Bool}})
PortfolioOptimisers.assert_carry_covers_an_asset
PortfolioOptimisers.fold_coverage
PortfolioOptimisers.update_online_estimator(pe::Union{HighOrderPriorEstimator, BlackLittermanPrior})
```
