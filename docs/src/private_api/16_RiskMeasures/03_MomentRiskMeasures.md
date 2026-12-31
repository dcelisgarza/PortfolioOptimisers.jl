```@meta
Description = "Moment Risk Measures, private API of PortfolioOptimisers.jl: AbstractMomentMeasureAlgorithm, AbstractLowOrderMomentMeasureAlgorithm, …"
```

# Moment Risk Measures: private API

```@docs
AbstractMomentMeasureAlgorithm
AbstractLowOrderMomentMeasureAlgorithm
AbstractHighOrderMomentMeasureAlgorithm
LoHiOrderMoment
calc_moment_target(::LoHiOrderMoment{<:Any, Nothing, Nothing, <:Any}, ::Any, x::VecNum)
calc_moment_target(r::LoHiOrderMoment{<:Any, <:StatsBase.AbstractWeights, Nothing, <:Any}, ::Any, x::VecNum)
calc_moment_target(r::LoHiOrderMoment{<:Any, <:Any, <:VecNum, <:Any}, w::VecNum, ::Any)
calc_moment_target(r::LoHiOrderMoment{<:Any, <:Any, <:VectorScalar, <:Any}, w::VecNum, ::Any)
calc_moment_target(r::LoHiOrderMoment{<:Any, <:Any, <:Number, <:Any}, ::Any, ::Any)
calc_deviations_vec(r::LoHiOrderMoment, w::VecNum, X::MatNum, fees::Option{<:Fees} = nothing)
calc_deviations_vec(r::LoHiOrderMoment, x::VecNum)
resolve_deferred_quantities(r::LowOrderMoment, pr::AbstractPriorResult)
resolve_deferred_quantities(r::HighOrderMoment, pr::AbstractPriorResult)
PortfolioOptimisers.resolve_target_slot
even_moment_divisor
moment_risk
```
