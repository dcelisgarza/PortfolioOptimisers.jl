```@meta
Description = "Online (b), private API of PortfolioOptimisers.jl: Online_Option, Onl, CVE_Onl, assert_sample_buffer, online_candidate_fields, online_fields, …"
```

# Online (b): private API

```@docs
PortfolioOptimisers.Online_Option
PortfolioOptimisers.Onl
PortfolioOptimisers.CVE_Onl
PortfolioOptimisers.assert_sample_buffer(::PortfolioOptimisers.Online)
PortfolioOptimisers.online_candidate_fields
PortfolioOptimisers.online_fields
PortfolioOptimisers.update_online_estimator
PortfolioOptimisers.estimator_fields
PortfolioOptimisers.online_entry_state
PortfolioOptimisers.assert_cold_carry_entry
PortfolioOptimisers.online_wrapper_path
PortfolioOptimisers.seed_window_path
PortfolioOptimisers.assert_batch_entry
PortfolioOptimisers.online_state_seed(::Union{PortfolioOptimisers.AbstractEstimator, StatsBase.CovarianceEstimator}, ::PortfolioOptimisers.Option{<:Integer})
PortfolioOptimisers.tree_path
PortfolioOptimisers.element_path
PortfolioOptimisers.TD_Option
PortfolioOptimisers.TD
PortfolioOptimisers.fold_less_value
PortfolioOptimisers.NestedScheduleHolder
PortfolioOptimisers.schedule_reachable
PortfolioOptimisers.nested_schedule_fields
PortfolioOptimisers.assert_time_dependent_substitution
PortfolioOptimisers.substitute_time_dependent_entries
PortfolioOptimisers.time_dependent_stand_in
```
