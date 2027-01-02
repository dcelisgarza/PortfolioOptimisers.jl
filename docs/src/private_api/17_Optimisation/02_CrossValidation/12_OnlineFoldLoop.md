```@meta
Description = "Online fold loop, private API of PortfolioOptimisers.jl: fit_fold_result, ScheduledOnlineEstimator, resolve_step_schedules, resolve_schedule_value, …"
```

# [Online fold loop: private API](@id private-api-online-fold-loop)

A scheme built by [`OnlineIndexWalkForward`](@ref), [`OnlineDateWalkForward`](@ref) or [`OnlineHindsightSplit`](@ref) is an online scheme. With an online scheme, [`PortfolioOptimisers.fold_loop`](@ref) does not refit the estimator on each training window. It fits one estimator on the first training window. At each later fold it adds to that estimator only the rows that the training window gained, by default with [`partial_fit!`](@ref).

The loop then gives the callback a [`PortfolioOptimisers.Fold`](@ref) whose `train` field is `nothing`, because the estimator already holds the training rows. Where a batch fold refits, this fold calls `optimise(opt)` with no returns. At fold `i` the estimator holds every row up to the end of the training window. The batch expanding-window fold reads the same rows. The weights of each fold are therefore those of the batch walk-forward, to the tolerance of the moment estimates and of the solver.

A [`TimeDependent`](@ref) schedule can change the prior, the whole optimiser, or the allocation set or the rule of an [`OnlinePortfolioSelection`](@ref), from fold to fold. The state describes the rows that one estimator added, so it cannot pass to another. At a fold where the entry changes, [`PortfolioOptimisers.swap_step_schedules`](@ref) starts the new entry with no state and adds every row of the training window to it. At a fold with the same entry the loop adds only the new rows. Each fold still gives the weights of the batch walk-forward.

```@docs
PortfolioOptimisers.fit_fold_result
PortfolioOptimisers.ScheduledOnlineEstimator
PortfolioOptimisers.resolve_step_schedules
PortfolioOptimisers.resolve_schedule_value
PortfolioOptimisers.threaded_schedule
PortfolioOptimisers.rebuild_step_estimator
PortfolioOptimisers.StepScheduleMask
PortfolioOptimisers.mask_head_fallback
PortfolioOptimisers.step_scheduled_estimator
PortfolioOptimisers.holds_step_schedule
PortfolioOptimisers.swap_step_schedules
PortfolioOptimisers.stepped_estimator
PortfolioOptimisers.thread_online_folds!
PortfolioOptimisers.online_folds
PortfolioOptimisers.online_step_fold
PortfolioOptimisers.one_previous_portfolio
PortfolioOptimisers.place_fold_weights
PortfolioOptimisers.carry_fold_state(est, ::Any, ::Any = nothing)
PortfolioOptimisers.step_context
```
