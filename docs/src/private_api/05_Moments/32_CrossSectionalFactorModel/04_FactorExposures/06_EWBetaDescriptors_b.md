```@meta
Description = "EW beta descriptors (b), private API of PortfolioOptimisers.jl: ExpWeightedMacroSensitivityState, ExpWeightedDownsideBetaState, CarriedReference, Base.copy, …"
```

# EW beta descriptors (b): private API

## Types

```@docs
ExpWeightedMacroSensitivityState
ExpWeightedDownsideBetaState
CarriedReference
```

## Functions

```@docs
Base.copy(x::PortfolioOptimisers.ExpWeightedMacroSensitivityState)
ew_macro_beta
ew_macro_slope
ew_macro_partial
ew_macro_reference
ew_macro_windows
ew_macro_refuse
Base.copy(x::PortfolioOptimisers.ExpWeightedDownsideBetaState)
ew_downside_beta_state
ew_downside_beta_series!
ew_downside_beta_step!
ew_macro_state
ew_beta_fold
show_fields(de::Union{PortfolioOptimisers.ExpWeightedBeta, PortfolioOptimisers.ExpWeightedMacroSensitivity, PortfolioOptimisers.ExpWeightedDownsideBeta})
```
