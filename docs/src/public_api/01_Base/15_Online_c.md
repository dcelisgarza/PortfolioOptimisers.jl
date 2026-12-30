```@meta
Description = "Online (c), public API of PortfolioOptimisers.jl: TimeDependent, NoDefault, PreviousWeightsFunction, AbstractTimeDependentCallable."
```

# Online (c)

A [`TimeDependent`](@ref) schedule gives a field of an optimiser, or of an estimator that an optimiser holds, one value for each fold of a backtest. The fold loops read it, and the estimators of the moments take it in their fields, so the page holds the type and the values that it takes.

```@docs
TimeDependent
NoDefault
PreviousWeightsFunction
PortfolioOptimisers.AbstractTimeDependentCallable
```
