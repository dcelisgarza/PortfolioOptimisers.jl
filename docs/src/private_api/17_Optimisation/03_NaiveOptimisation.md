```@meta
Description = "Naive optimisation, private API of PortfolioOptimisers.jl: AbstractNaiveOptimisationEstimator, is_time_dependent, reset_time_dependent_estimator, …"
```

# Naive optimisation: private API

```@docs
AbstractNaiveOptimisationEstimator
is_time_dependent(opt::AbstractNaiveOptimisationEstimator)
reset_time_dependent_estimator(opt::AbstractNaiveOptimisationEstimator)
assert_internal_optimiser(::AbstractNaiveOptimisationEstimator)
assert_external_optimiser(::AbstractNaiveOptimisationEstimator)
naive_optimiser_td_defaults
assert_name_keyed_sets
assert_external_optimiser(opt::InverseVolatility)
CoverFixedPointFit
cover_fixed_point
coverage_finaliser_reduction
PortfolioOptimisers.group_frames(::InverseVolatility)
PortfolioOptimisers.group_frames(::Union{EqualWeighted, RandomWeighted, BestConstantRebalancedPortfolio})
```
