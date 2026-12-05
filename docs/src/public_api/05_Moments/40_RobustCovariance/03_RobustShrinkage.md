```@meta
Description = "Robust shrinkage, public API of PortfolioOptimisers.jl: AbstractRobustShrinkageIntensity, AbstractSubsetShrinkageIntensity, AbstractJointFitRule, …"
```

# Robust shrinkage

```@docs
AbstractRobustShrinkageIntensity
AbstractSubsetShrinkageIntensity
AbstractJointFitRule
ClimbJointFit
FixPilotCentre
BisectJointFit
ConditionNumberIntensity
SphericityIntensity
OracleIntensity
AsymptoticIntensity
AbstractTylerShrinkageAlgorithm
TraceNormalisedShrinkage
PenalisedShrinkage
MCDShrinkage
TylerShrinkage
port_opt_view(shr::Union{MCDShrinkage{<:MatNum}, TylerShrinkage{<:Any, <:MatNum}}, i, args...)
```

## References

```@bibliography
Pages = [@__FILE__]
Canonical = false
```
