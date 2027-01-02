```@meta
Description = "Weights to shares, private API of PortfolioOptimisers.jl: WEIGHTS_TO_SHARES_FIELDS, assert_weights_to_shares, weights_to_shares_td_defaults, …"
```

# Weights to shares: private API

## Construction

```@docs
WEIGHTS_TO_SHARES_FIELDS
assert_weights_to_shares
weights_to_shares_td_defaults
is_time_dependent(s::WeightsToShares)
```

## The step in a pipeline

```@docs
run_step(s::WeightsToShares, ctx::PipelineContext, ::Option{PipelineStep})
allocation_prices
maybe_inject_step(alg::AbstractFiniteAllocationOptimisationEstimator, ::PipelineContext)
pipeline_step_view(s::WeightsToShares, idx, X)
allocation_input_view
held_prices
last_price_row
```

## The weights that a prediction scores

```@docs
step_weights_source
pipeline_weights_source
weights_source_result
RealisedWeightsResult
```

## The entry checks and the folds

```@docs
assert_allocation_input
allocation_pipeline
assert_allocation_entry
assert_allocation_folds
pipeline_of_fold
```
