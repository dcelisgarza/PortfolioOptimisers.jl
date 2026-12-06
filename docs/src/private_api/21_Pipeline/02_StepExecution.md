```@meta
Description = "Step execution, private API of PortfolioOptimisers.jl: run_step, require_slot, set_slot, uncertainty_step_source, resolve_constraint_target, …"
```

# Step execution: private API

A `run_step` method is the only code that connects an estimator family to a pipeline. It reads the slots of the [`PipelineContext`](@ref) that its estimator needs, and calls the function that the family uses outside a pipeline: [`prior`](@ref) for a prior estimator, [`clusterise`](@ref) for a clustering estimator, [`optimise`](@ref) for an optimiser, and [`fit_preprocessing`](@ref) and [`apply_preprocessing`](@ref) for a preprocessing estimator. It then writes the slot that the family produces.

The estimators do not depend on the pipeline code, and their docstrings are with their own families. The preprocessing estimators, for example, are on the [preprocessing](@ref private-api-preprocessing) page.

```@docs
run_step
require_slot
set_slot
uncertainty_step_source
resolve_constraint_target
pipeline_asset_sets
add_constraint_result
```

## The frame of a step

A step that reads the returns reads them from the source that its own reader states in its `x_src` field. A [`PipelineStep`](@ref) holds no source. The steps whose values the last optimiser receives join the group of that optimiser, and the readers that those values replace leave it. The [`Pipeline`](@ref) constructor warns on that group, and it refuses a prior step that fits on the excess returns and feeds an optimiser with a data benchmark.

```@docs
reader_frames(::PipelineStep, ::AbstractString, ::Bool)
step_prior
pipe_step_targets
pipe_target_paths
pipe_config_paths
pipe_prior_estimator
cut_frames
cut_children
cut_slot_frames
optimisation_steps
front_steps
pipe_terminal_optimiser
pipeline_frames
pipeline_received
pipeline_gap_sources
run_group_step
group_returns_view
universe_step_view
input_universe
input_universe_returns
universe_index
UniverseMatrix
pipeline_step_view
pipeline_refits
terminal_frames
pipe_data_benchmark_path
assert_pipeline_data_benchmark
```

A [`TrainTestSplit`](@ref) and an [`ObservationWindow`](@ref) are the two steps whose written slot does not follow from their type. Each narrows whichever data slot the pipeline input filled, the prices or the returns. [`pipe_writes`](@ref) returns `:split` or `:window` for them, which is not a slot, so the pipeline treats each step as one that writes nothing. The docstrings of `run_step`, [`pipe_reads`](@ref) and [`pipe_writes`](@ref) cover the `run_step` methods of the split and of the window, and their slot declarations.
