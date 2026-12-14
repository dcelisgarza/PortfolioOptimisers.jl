```@meta
Description = "EW beta descriptors (b), public API of PortfolioOptimisers.jl: ExpWeightedMacroSensitivity, ExpWeightedDownsideBeta, descriptor, partial_fit!, merge_states."
```

# EW beta descriptors (b)

## Types

```@docs
ExpWeightedMacroSensitivity
ExpWeightedDownsideBeta
```

## Functions

```@docs
descriptor(de::ExpWeightedMacroSensitivity, rd::ReturnsResult)
descriptor(de::ExpWeightedDownsideBeta, rd::ReturnsResult)
PortfolioOptimisers.partial_fit!(de::Union{ExpWeightedBeta, ExpWeightedMacroSensitivity, ExpWeightedDownsideBeta}, rd::ReturnsResult)
merge_states(::PortfolioOptimisers.ExpWeightedMacroSensitivityState, ::PortfolioOptimisers.ExpWeightedMacroSensitivityState)
merge_states(::PortfolioOptimisers.ExpWeightedDownsideBetaState, ::PortfolioOptimisers.ExpWeightedDownsideBetaState)
```

## References

```@bibliography
Pages = [@__FILE__]
Canonical = false
```
