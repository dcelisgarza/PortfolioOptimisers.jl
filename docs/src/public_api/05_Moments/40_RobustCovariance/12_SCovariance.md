```@meta
Description = "S covariance, public API of PortfolioOptimisers.jl: AbstractSAlgorithm, DetS, FastS, RobustStartS, AbstractDegenerateStartRule, DropDegenerateStart, …"
```

# S covariance

```@docs
AbstractSAlgorithm
DetS
FastS
RobustStartS
AbstractDegenerateStartRule
DropDegenerateStart
PortfolioOptimisers.degenerate_start_scale
SCovariance
PortfolioOptimisers.s_starts
PortfolioOptimisers.s_refine
PortfolioOptimisers.s_isteps
StatsAPI.fit(ce::SCovariance, X::MatNum; dims::Int = 1, mean = nothing, kwargs...)
```

## References

```@bibliography
Pages = [@__FILE__]
Canonical = false
```
