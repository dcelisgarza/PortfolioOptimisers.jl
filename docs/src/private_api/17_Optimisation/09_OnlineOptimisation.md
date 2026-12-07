```@meta
Description = "Online optimisation, private API of PortfolioOptimisers.jl: step_active_mask, prior_step_returns, fold_prior, fold_context, fold_returns, fold_optimiser, …"
```

# Online optimisation: private API

```@docs
PortfolioOptimisers.step_active_mask
PortfolioOptimisers.prior_step_returns
PortfolioOptimisers.fold_prior
PortfolioOptimisers.fold_context
PortfolioOptimisers.fold_returns
PortfolioOptimisers.fold_optimiser
PortfolioOptimisers.online_state_seed(::Union{EqualWeighted, RandomWeighted, BestConstantRebalancedPortfolio}, max_history::PortfolioOptimisers.Option{<:Integer})
PortfolioOptimisers.carry_fold_state(est::Union{PortfolioOptimisers.HierarchicalRiskParity{<:Any, <:PortfolioOptimisers.SpectralSeriation}, PortfolioOptimisers.SchurComplementHierarchicalRiskParity{<:Any, <:PortfolioOptimisers.SpectralSeriation}}, res::Union{PortfolioOptimisers.HierarchicalRiskParityResult{<:Any, <:PortfolioOptimisers.SpectralSeriationResult}, PortfolioOptimisers.SchurComplementHierarchicalRiskParityResult{<:Any, <:Any, <:PortfolioOptimisers.SpectralSeriationResult}}, umap::PortfolioOptimisers.Option{<:Tuple{AbstractVector{<:Integer}, Integer}} = nothing)
PortfolioOptimisers.carry_fold_state(est::Stacking, res::PortfolioOptimisers.StackingResult, umap::PortfolioOptimisers.Option{<:Tuple{AbstractVector{<:Integer}, Integer}} = nothing)
PortfolioOptimisers.universe_map
PortfolioOptimisers.fold_context_names
PortfolioOptimisers.update_online_estimator(opt::PortfolioOptimisers.JuMPOptimisationEstimator)
PortfolioOptimisers.online_unreached_path
PortfolioOptimisers.assert_stateless_schedule
PortfolioOptimisers.assert_online_entry(::TimeDependent)
PortfolioOptimisers.assert_online_fee_source(::Any, ::Any)
PortfolioOptimisers.assert_step_tracks_no_series
PortfolioOptimisers.step_fallback
PortfolioOptimisers.read_out_fallback
PortfolioOptimisers.returns_result(host::Union{JuMPOptimiser, PortfolioOptimisers.BaseClusteringOptimisationEstimator, InverseVolatility, NestedClustered, PortfolioOptimisers.BaseStackingOptimisationEstimator, PortfolioOptimisers.BaseSubsetResamplingOptimisationEstimator})
PortfolioOptimisers.held_timestamps
PortfolioOptimisers.batch_without_state
PortfolioOptimisers.batch_from_state
PortfolioOptimisers.read_folded_prior
PortfolioOptimisers.show_fields(opt::Union{JuMPOptimiser, PortfolioOptimisers.BaseClusteringOptimisationEstimator, InverseVolatility, EqualWeighted, RandomWeighted, BestConstantRebalancedPortfolio, NestedClustered, PortfolioOptimisers.BaseStackingOptimisationEstimator, PortfolioOptimisers.BaseSubsetResamplingOptimisationEstimator})
PortfolioOptimisers.optimiser_shared_series_rows
PortfolioOptimisers.prior_shared_series_rows
PortfolioOptimisers.intersect_kept_rows
PortfolioOptimisers.optimiser_shared_series_view
PortfolioOptimisers.window_coverage_flags
PortfolioOptimisers.optimiser_coverage_flags
PortfolioOptimisers.optimiser_gap_source
PortfolioOptimisers.fits_prior
PortfolioOptimisers.set_result_prior
```
