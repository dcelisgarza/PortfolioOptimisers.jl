```@meta
Description = "Cross-Sectional Weights, public API of PortfolioOptimisers.jl: AbstractCrossSectionalWeightsAlgorithm, MarketCapWeights, BlendedInverseVarianceWeights, …"
```

# [Cross-Sectional Weights](@id api-cross-sectional-weights)

## Types

```@docs
AbstractCrossSectionalWeightsAlgorithm
MarketCapWeights
BlendedInverseVarianceWeights
```

The inverse variance fill rule of a [`BlendedInverseVarianceWeights`](@ref) states the weight of an asset with no variance estimate, such as a new listing. [`CapitalisationInverseVarianceFill`](@ref), the default, keeps its whole capitalisation weight. [`ZeroInverseVarianceFill`](@ref) gives it the share `1 - lambda` of that weight.

```@docs
AbstractInverseVarianceFillRule
CapitalisationInverseVarianceFill
ZeroInverseVarianceFill
capitalisation_weight_mask
```

## Functions

```@docs
cross_sectional_weights_initial
cross_sectional_weights_refine
needs_second_pass
```

## References

```@bibliography
Pages = [@__FILE__]
Canonical = false
```
