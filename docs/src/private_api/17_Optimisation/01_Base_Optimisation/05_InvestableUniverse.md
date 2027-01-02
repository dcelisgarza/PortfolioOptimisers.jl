```@meta
Description = "Investable universe, private API of PortfolioOptimisers.jl: investable_index, investable_reduction, coverage_reduction, expand_investable_weights, …"
```

# Investable universe: private API

```@docs
investable_index
investable_reduction(pr::AbstractPriorResult, opt::AbstractOptimisationEstimator, rd::Option{<:ReturnsResult}, ::Nothing)
coverage_reduction(opt::AbstractOptimisationEstimator, rd::ReturnsResult)
expand_investable_weights
failed_hold_weights
assert_internal_optimiser(::AbstractNonFiniteAllocationOptimisationResult)
assert_external_optimiser(::AbstractNonFiniteAllocationOptimisationResult)
non_investable_universe
distance_reader_entry_mask
PortfolioOptimisers.shared_series_solve
PortfolioOptimisers.covered_solve
PortfolioOptimisers.uncovered_window_failure
PortfolioOptimisers.walk_fallbacks
PortfolioOptimisers.batch_optimise
PortfolioOptimisers.assert_returns_data_entry
PortfolioOptimisers.returns_data_entry_message
```
