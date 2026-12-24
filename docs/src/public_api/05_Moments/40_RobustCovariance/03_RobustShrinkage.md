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
AbstractFixedFitRule
TakePilotIntensity
AbstractSubspaceShareTest
LineShareTest
SubspaceShareTest
ConditionNumberIntensity
SphericityIntensity
OracleIntensity
AsymptoticIntensity
AbstractTylerShrinkageAlgorithm
TraceNormalisedShrinkage
PenalisedShrinkage
MinimumCovarianceDeterminantShrinkage
TylerShrinkage
port_opt_view(shr::Union{MinimumCovarianceDeterminantShrinkage{<:Union{MatNum, TimeDependent}}, TylerShrinkage{<:Any, <:Union{MatNum, TimeDependent}}}, i, args...)
```

## References

```@bibliography
Pages = [@__FILE__]
Canonical = false
```
