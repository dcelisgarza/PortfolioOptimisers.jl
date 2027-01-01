```@meta
Description = "Online Pipeline, private API of PortfolioOptimisers.jl: PipelineResume, PipelineBufferState, steps_read_estimation_mask, fold_pipeline_owner, …"
```

# [Online Pipeline: private API](@id private-api-online-pipeline)

```@docs
PortfolioOptimisers.PipelineResume
PortfolioOptimisers.PipelineBufferState
PortfolioOptimisers.steps_read_estimation_mask
PortfolioOptimisers.fold_pipeline_owner
PortfolioOptimisers.fit_pipeline_from_state
PortfolioOptimisers.pipeline_returns_result
PortfolioOptimisers.fit_data_step_from_state
PortfolioOptimisers.fit_owner_from_state
PortfolioOptimisers.view_owner
PortfolioOptimisers.pipeline_fold_fit
PortfolioOptimisers.step_estimator
PortfolioOptimisers.step_declaration
PortfolioOptimisers.rewrap_step
PortfolioOptimisers.replace_step
PortfolioOptimisers.is_data_step
PortfolioOptimisers.is_universe_step
PortfolioOptimisers.is_row_owner
PortfolioOptimisers.pipeline_row_owner
PortfolioOptimisers.online_entry_state(p::Pipeline)
PortfolioOptimisers.pipeline_online_member
PortfolioOptimisers.fold_step_declaration
PortfolioOptimisers.step_online_member
PortfolioOptimisers.step_online_cap
PortfolioOptimisers.assert_online_entry(p::Pipeline)
PortfolioOptimisers.assert_online_owner
PortfolioOptimisers.assert_online_fee_source(p::Pipeline, pws)
PortfolioOptimisers.assert_pipeline_entry
PortfolioOptimisers.pipe_writes(o::Online)
PortfolioOptimisers.run_step(o::Online, ::PortfolioOptimisers.PipelineContext, ::PortfolioOptimisers.Option{PortfolioOptimisers.PipelineStep} = nothing)
PortfolioOptimisers.update_online_estimator(p::Pipeline)
PortfolioOptimisers.update_online_estimator(ps::PipelineStep)
is_time_dependent(o::Online{<:Pipeline})
PortfolioOptimisers.show_fields(p::Pipeline)
PortfolioOptimisers.copy_states(p::Pipeline)
PortfolioOptimisers.copy_states(ps::PipelineStep)
PortfolioOptimisers.held_timestamps(p::Pipeline)
PortfolioOptimisers.held_timestamps(cache::PortfolioOptimisers.PipelineBufferState)
PortfolioOptimisers.carry_fold_state(pipe::Pipeline, pred::PortfolioOptimisers.PredictionResult)
PortfolioOptimisers.carry_optimisation_step
PortfolioOptimisers.universe_names(::Pipeline, cache::PortfolioOptimisers.PipelineBufferState)
```
