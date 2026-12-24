```@meta
Description = "JuMP weight finaliser, private API of PortfolioOptimisers.jl: minimiser_levels, powered_weight_levels, target_level_ratio, target_scale, …"
```

# JuMP weight finaliser: private API

```@docs
minimiser_levels
powered_weight_levels
target_level_ratio
target_scale
set_scaled_finaliser_alg!
PortfolioOptimisers.risk_contribution_constraints(::Variance, ::JuMPWeightFinaliser, ::Any)
PortfolioOptimisers.reader_frames(::JuMPWeightFinaliser, ::AbstractString, ::Bool)
programme_finalised_weights
finaliser_prior
PortfolioOptimisers.fit_finaliser_prior
PortfolioOptimisers.step_finaliser
PortfolioOptimisers.is_time_dependent(::JuMPWeightFinaliser)
set_finaliser_block!
set_finaliser_bounds!
finaliser_budget
holds_block_slot
resolve_tracked_risk_rows
```
