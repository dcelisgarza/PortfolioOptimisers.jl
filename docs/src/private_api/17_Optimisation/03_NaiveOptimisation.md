```@meta
Description = "Naive optimisation, private API of PortfolioOptimisers.jl: NaiveOptimisationEstimator, is_time_dependent, reset_time_dependent_estimator, …"
```

# Naive optimisation: private API

```@docs
NaiveOptimisationEstimator
is_time_dependent(opt::NaiveOptimisationEstimator)
reset_time_dependent_estimator(opt::NaiveOptimisationEstimator)
assert_internal_optimiser(::NaiveOptimisationEstimator)
assert_external_optimiser(::NaiveOptimisationEstimator)
naive_optimiser_td_defaults
assert_external_optimiser(opt::InverseVolatility)
failed_hold_weights
CoverFixedPointFit
cover_fixed_point
coverage_finaliser_reduction
PortfolioOptimisers.group_frames(::InverseVolatility)
PortfolioOptimisers.group_frames(::Union{EqualWeighted, RandomWeighted, BestConstantRebalancedPortfolio})
```
