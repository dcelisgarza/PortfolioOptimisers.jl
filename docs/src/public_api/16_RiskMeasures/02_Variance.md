```@meta
Description = "Variance, public API of PortfolioOptimisers.jl: QuadraticRiskExpression, SquaredSOCRiskExpression, RSOCRiskExpression, SOCRiskExpression, RatioFormulation, …"
```

# Variance

```@docs
QuadraticRiskExpression
SquaredSOCRiskExpression
RSOCRiskExpression
SOCRiskExpression
RatioFormulation
SquareRootRatio
LinearRatio
Variance
StandardDeviation
UncertaintySetVariance
factory(r::Variance, pr::AbstractPriorResult, args...; kwargs...)
factory(r::StandardDeviation, pr::AbstractPriorResult, args...; kwargs...)
factory(r::UncertaintySetVariance, pr::AbstractPriorResult, ::Any, ucs::Option{<:UcSE_UcS} = nothing, args...; kwargs...)
factory(r::UncertaintySetVariance, pr::AbstractPriorResult, ::Any, rd::ReturnsResult, args...; kwargs...)
factory(r::UncertaintySetVariance, pr::AbstractPriorResult, ucs::Option{<:UcSE_UcS} = nothing; kwargs...)
factory(r::UncertaintySetVariance, ucs::UcSE_UcS, pr::Option{<:AbstractPriorResult} = nothing; kwargs...)
obs_weights_view(r::UncertaintySetVariance, i)
```

## References

```@bibliography
Pages = [@__FILE__]
Canonical = false
```
