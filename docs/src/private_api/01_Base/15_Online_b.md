```@meta
Description = "Online (b), private API of PortfolioOptimisers.jl: merge_buffer_array, merge_buffer_gaps, trim_merged_array, Base.copy, copy_buffer_array, …"
```

# Online (b): private API

```@docs
PortfolioOptimisers.merge_buffer_array
PortfolioOptimisers.merge_buffer_gaps
PortfolioOptimisers.trim_merged_array
Base.copy(x::PortfolioOptimisers.SampleBufferState)
PortfolioOptimisers.copy_buffer_array
PortfolioOptimisers.slice_buffer_mask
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
```
