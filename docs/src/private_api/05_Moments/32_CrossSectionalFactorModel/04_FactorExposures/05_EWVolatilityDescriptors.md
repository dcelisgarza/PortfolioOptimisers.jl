```@meta
Description = "EW volatility descriptors, private API of PortfolioOptimisers.jl: ExpWeightedVolatilityState, ew_variance_estimator, ew_volatility_input, …"
```

# EW volatility descriptors: private API

## Types

```@docs
ExpWeightedVolatilityState
```

## Functions

```@docs
ew_variance_estimator
ew_volatility_input
assert_mask_aware_variance
assert_variance_scale
window_leaves_warmup
ew_residual_returns
ew_residual_unresolved!
Base.copy(x::PortfolioOptimisers.ExpWeightedVolatilityState)
ew_volatility_parts
ew_volatility_state
ew_volatility_variance
ew_volatility_fold
assert_ew_volatility_finite
show_fields(de::Union{PortfolioOptimisers.ExpWeightedVolatility, PortfolioOptimisers.ExpWeightedResidualVolatility})
```
