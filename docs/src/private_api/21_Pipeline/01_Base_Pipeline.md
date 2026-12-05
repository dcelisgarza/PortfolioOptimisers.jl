```@meta
Description = "Base Pipeline, private API of PortfolioOptimisers.jl: PIPELINE_DATA_SLOTS, PIPELINE_SLOTS, PIPELINE_TERMINAL_SLOTS, PIPELINE_INVALIDATES, …"
```

# Base Pipeline: private API

This page has the [`PipelineContext`](@ref) that keeps the output of each step in a named slot, the tables that name the slots and the targets of a constraint, and the functions that state which slots a step reads and writes.

The abstract types of the preprocessing estimators and of their results, the price-level result [`PricesResult`](@ref), and the functions that fit and apply preprocessing are on the [preprocessing](@ref private-api-preprocessing) page. They work without a pipeline, so this page does not document them.

```@docs
PIPELINE_DATA_SLOTS
PIPELINE_SLOTS
PIPELINE_TERMINAL_SLOTS
PIPELINE_INVALIDATES
PIPELINE_ROUTING_TARGETS
PIPELINE_OPTIONAL_TARGETS
PIPELINE_ACCUMULATING_TARGETS
PIPELINE_STEP_TARGETS
PIPELINE_THRESHOLD_TARGETS
PIPELINE_ASSET_SETS_MATRIX_TARGETS
TD_OptE_Opt_Inferable
PipelineContext
TargetedConstraint
PipelineUncertaintySets
unroutable_target
assert_terminal_order
pipe_writes
is_allocation_step
optimisation_step_index
```
