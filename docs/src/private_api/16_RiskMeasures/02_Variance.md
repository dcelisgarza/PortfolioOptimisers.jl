```@meta
Description = "Variance, private API of PortfolioOptimisers.jl: NSkeQuadFormulations, QuadSecondMomentFormulations, AbstractSecondMomentFormulation, …"
```

# Variance: private API

```@docs
NSkeQuadFormulations
QuadSecondMomentFormulations
AbstractSecondMomentFormulation
AbstractVarianceFormulation
assert_lift_corner
PortfolioOptimisers.checked_quadratic_form
holds_ucs_estimator
resolve_deferred_quantities(r::Variance, pr::AbstractPriorResult)
resolve_deferred_quantities(r::StandardDeviation, pr::AbstractPriorResult)
resolve_deferred_quantities(r::UncertaintySetVariance, pr::AbstractPriorResult)
resolve_ucs_measure
ucs_risk_measure
ucs_variance
PortfolioOptimisers.reader_frames(::UncertaintySetVariance, ::AbstractString, ::Bool)
```
