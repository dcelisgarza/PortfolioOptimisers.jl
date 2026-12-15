```@meta
Description = "EW mean descriptors, private API of PortfolioOptimisers.jl: ExpWeightedMeanState, half_life_decay, half_life_min_obs, assert_ew_decay, ew_mean_series, …"
```

# EW mean descriptors: private API

## Types

```@docs
ExpWeightedMeanState
```

## Functions

```@docs
half_life_decay
half_life_min_obs
assert_ew_decay
ew_mean_series
ew_mean_series!
Base.copy(x::PortfolioOptimisers.ExpWeightedMeanState)
ew_state_buffer
ew_mean_state
ew_mean_delayed!
ew_mean_fold
show_fields(de::Union{PortfolioOptimisers.ExpWeightedMean, PortfolioOptimisers.ExpWeightedVolumeRatio, PortfolioOptimisers.DaysToCover})
```
