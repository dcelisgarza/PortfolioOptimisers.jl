```@meta
Description = "Double bootstrap, public API of PortfolioOptimisers.jl: AbstractHurdleTarget, TypeOneRateTarget, OddsRatioTarget, meets_target, DoubleBootstrap, …"
```

# Double bootstrap

The hurdle for the t-statistics of many trials that one sample tests. [`multiple_testing_hurdle`](@ref) reads the returns of the trials, and [`DoubleBootstrap`](@ref) states the share of true trials and the target of the hurdle.

```@docs
AbstractHurdleTarget
TypeOneRateTarget
OddsRatioTarget
meets_target
DoubleBootstrap
DoubleBootstrapResult
multiple_testing_hurdle
```

## References

```@bibliography
Pages = [@__FILE__]
Canonical = false
```
