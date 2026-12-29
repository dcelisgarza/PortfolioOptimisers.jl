```@meta
Description = "Median Absolute Deviation Risk, private API of PortfolioOptimisers.jl: AbstractMedianCentringFunction, MedAbsDevMu, resolve_deferred_quantities, …"
```

# Median Absolute Deviation Risk: private API

```@docs
AbstractMedianCentringFunction
MedAbsDevMu
resolve_deferred_quantities(r::MedianAbsoluteDeviation, pr::AbstractPriorResult)
nothing_scalar_array_view(x::AbstractMedianCentringFunction, ::Any)
calc_moment_target(::MedianAbsoluteDeviation{<:Any, Nothing, <:MeanCentring, <:Any}, ::Any, x::VecNum)
calc_deviations_vec(r::MedianAbsoluteDeviation, w::VecNum, X::MatNum, fees::Option{<:Fees} = nothing)
calc_deviations_vec(r::MedianAbsoluteDeviation, x::VecNum)
weight_independent_target(::AbstractMedianCentringFunction)
```
