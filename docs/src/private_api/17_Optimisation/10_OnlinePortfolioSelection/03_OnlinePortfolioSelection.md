```@meta
Description = "Online Portfolio Selection, private API of PortfolioOptimisers.jl: online_selection_seed, fold_online_selection, fold_online_rows, online_selection_pin, …"
```

# Online Portfolio Selection: private API

```@docs
PortfolioOptimisers.online_selection_seed
PortfolioOptimisers.fold_online_selection
PortfolioOptimisers.fold_online_rows
PortfolioOptimisers.online_selection_pin
PortfolioOptimisers.online_selection_row!
PortfolioOptimisers.online_selection_step
PortfolioOptimisers.row_relatives
PortfolioOptimisers.MarkedRelatives
PortfolioOptimisers.cash_relative
PortfolioOptimisers.holds_book
PortfolioOptimisers.row_timestamp
PortfolioOptimisers.report_held_steps
PortfolioOptimisers.report_row_gaps
PortfolioOptimisers.buffer_returns_result
PortfolioOptimisers.buffer_column_view
PortfolioOptimisers.buffer_panel
PortfolioOptimisers.online_selection_result
PortfolioOptimisers.online_selection_failure
PortfolioOptimisers.batch_from_state(::OnlinePortfolioSelection)
PortfolioOptimisers.held_timestamps(opt::OnlinePortfolioSelection)
PortfolioOptimisers.update_online_estimator(opt::Union{OnlinePortfolioSelection, PreviousWeights})
PortfolioOptimisers.fees_carry_turnover
PortfolioOptimisers.assert_online_fee_source(opt::OnlinePortfolioSelection, pws)
PortfolioOptimisers.online_portfolio_selection_td_defaults
PortfolioOptimisers.is_time_dependent(opt::OnlinePortfolioSelection)
PortfolioOptimisers.static_allocation_set
PortfolioOptimisers.online_step_fold(opt::OnlinePortfolioSelection{<:Any, <:Any, <:Any, <:Any, <:Any, <:Any, <:Any, <:Any, <:Any, <:Any, <:PortfolioOptimisers.Option{<:PortfolioOptimisers.OnlinePortfolioSelectionState}}, ctx::PortfolioOptimisers.TimeDependentContext, rd::ReturnsResult)
PortfolioOptimisers.pinned_benchmark_names
PortfolioOptimisers.group_frames(::OnlinePortfolioSelection)
```
