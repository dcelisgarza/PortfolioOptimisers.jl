```@meta
Description = "Unit interval search, private API of PortfolioOptimisers.jl: bisect_unit_interval, search_unit_interval."
```

# Unit interval search: private API

The functions below search the unit interval for the smallest point at which a test passes. [`ConditionNumberAlpha`](@ref) finds its weight with `bisect_unit_interval`, and each search of a shrinkage intensity of [`TylerShrinkage`](@ref) uses the two functions.

```@docs
PortfolioOptimisers.bisect_unit_interval
PortfolioOptimisers.search_unit_interval
```
