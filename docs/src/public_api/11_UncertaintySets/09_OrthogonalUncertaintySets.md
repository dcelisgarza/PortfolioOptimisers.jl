```@meta
Description = "Orthogonal Uncertainty Sets, public API of PortfolioOptimisers.jl: AbstractOrthogonalScaling, AbstractOrthogonalityMetric, BenchmarkWeightMetric, …"
```

# Orthogonal Uncertainty Sets

```@docs
AbstractOrthogonalScaling
AbstractOrthogonalityMetric
BenchmarkWeightMetric
RegressionWeightMetric
InverseIdiosyncraticVarianceMetric
IdiosyncraticVarianceScaling
AbstractLeverageOneVariance
MeanLeverageOneVariance
ZeroLeverageOneVariance
OrthogonalUncertaintySet
orthogonal_scaling
orthogonality_weights
cross_sectional_diagnostic_weights
leverage_one_variance_value
ucs(ue::OrthogonalUncertaintySet, pr::AbstractPriorResult; kwargs...)
mu_ucs(ue::OrthogonalUncertaintySet, pr::AbstractPriorResult; kwargs...)
sigma_ucs(ue::OrthogonalUncertaintySet, pr::AbstractPriorResult; kwargs...)
```

## References

```@bibliography
Pages = [@__FILE__]
Canonical = false
```
