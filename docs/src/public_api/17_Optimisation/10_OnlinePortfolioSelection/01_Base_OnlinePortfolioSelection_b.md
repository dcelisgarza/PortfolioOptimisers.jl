```@meta
Description = "Base Online Portfolio Selection (b), public API of PortfolioOptimisers.jl: online_update!, rule_state_seed, projection_geometry, rows_needed, …"
```

# Base Online Portfolio Selection (b)

This page has the functions that every online portfolio selection rule shares. `online_update!` is the one function a new rule must write. The other functions start and update the state of a rule and of a schedule. A first-order rule can hold a learning-rate schedule in place of a fixed step size, and the abstract type of the schedules is also on this page.

```@docs
PortfolioOptimisers.online_update!
PortfolioOptimisers.rule_state_seed
PortfolioOptimisers.projection_geometry
PortfolioOptimisers.rows_needed(::PortfolioOptimisers.AbstractOnlinePortfolioSelectionAlgorithm)
PortfolioOptimisers.AbstractLearningRateSchedule
PortfolioOptimisers.learning_rate
PortfolioOptimisers.restart
PortfolioOptimisers.schedule_state_seed
PortfolioOptimisers.schedule_update!
PortfolioOptimisers.mixing_share
PortfolioOptimisers.reads_period_row
PortfolioOptimisers.schedule_state_view
PortfolioOptimisers.merge_states(::PortfolioOptimisers.OnlinePortfolioSelectionState, ::PortfolioOptimisers.OnlinePortfolioSelectionState)
PortfolioOptimisers.port_opt_view(x::PortfolioOptimisers.OnlinePortfolioSelectionState, i, args...)
PortfolioOptimisers.price_relative
```
