```@meta
Description = "Regime adjusted exp weighted covariance (a), private API of PortfolioOptimisers.jl: RegimeAdjustedCovarianceState, warmup_decays, update_var_cor!, …"
```

# Regime adjusted exp weighted covariance (a): private API

## Types

```@docs
RegimeAdjustedCovarianceState
```

## Functions

```@docs
warmup_decays
update_var_cor!
bias_corrected_covariance
update_regime!
process_observation!(cache::RegimeAdjustedCovarianceState, ce::RegimeAdjustedExpWeightedCovariance, X::VecNum, emsk::Option{<:AbstractVector{<:Bool}}, amsk::Option{<:AbstractVector{<:Bool}})
apply_active_mask!
assert_regime_target
regime_adjusted_covariance_pass!
```
