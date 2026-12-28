```@meta
Description = "EW volatility descriptors, public API of PortfolioOptimisers.jl: ExpWeightedVolatility, ExpWeightedResidualVolatility, descriptor, partial_fit!, …"
```

# [EW volatility descriptors](@id api-ew-volatility-descriptors)

## Types

```@docs
ExpWeightedVolatility
ExpWeightedResidualVolatility
```

## Functions

```@docs
descriptor(de::ExpWeightedVolatility, rd::ReturnsResult)
descriptor(de::ExpWeightedResidualVolatility, rd::ReturnsResult)
PortfolioOptimisers.partial_fit!(de::Union{ExpWeightedVolatility{<:RegimeAdjustedExpWeightedVariance}, ExpWeightedResidualVolatility{<:Any, <:RegimeAdjustedExpWeightedVariance}}, rd::ReturnsResult)
merge_states(::PortfolioOptimisers.ExpWeightedVolatilityState, ::PortfolioOptimisers.ExpWeightedVolatilityState)
ExpWeightedDownsideVolatility
ExpWeightedResidualDownsideVolatility
PortfolioOptimisers.fits_correlation
```
