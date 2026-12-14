```@meta
Description = "EW mean descriptors, public API of PortfolioOptimisers.jl: ExpWeightedMean, ExpWeightedVolumeRatio, DaysToCover, descriptor, partial_fit!, merge_states, …"
```

# [EW mean descriptors](@id api-ew-mean-descriptors)

## Types

```@docs
ExpWeightedMean
ExpWeightedVolumeRatio
DaysToCover
```

## Functions

```@docs
descriptor(de::ExpWeightedMean, rd::ReturnsResult)
PortfolioOptimisers.partial_fit!(de::Union{ExpWeightedMean, ExpWeightedVolumeRatio, DaysToCover}, rd::ReturnsResult)
merge_states(::PortfolioOptimisers.ExpWeightedMeanState, ::PortfolioOptimisers.ExpWeightedMeanState)
ExpWeightedMomentum
ExpWeightedShareTurnover
ExpWeightedAmihudIlliquidity
```
