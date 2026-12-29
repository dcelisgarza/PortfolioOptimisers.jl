```@meta
Description = "Propagatable, public API of PortfolioOptimisers.jl: @propagatable, @fprop, @vprop, @pprop, @wprop, @cprop, @oprop, asset_axis_fields, factory."
```

# Propagatable

## Utility functions

```@docs
@propagatable
@fprop
@vprop
@pprop
@wprop
@cprop
@oprop
asset_axis_fields
```

## Summary statistics

Some estimators and constraints reduce a vector to one number, such as its minimum, mean, median or maximum. Each type below names one reduction, and some of them take observation weights. `vector_to_scalar_measure` applies the reduction to a vector.

```@docs
factory(mv::MeanValue, args...; kwargs...)
factory(mdv::MedianValue, args...; kwargs...)
factory(sv::StandardDeviationValue, args...; kwargs...)
factory(vv::VarianceValue, args...; kwargs...)
factory(msv::StandardisedValue, args...; kwargs...)
```
