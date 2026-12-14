```@meta
Description = "MCD covariance, public API of PortfolioOptimisers.jl: AbstractRobustReweighting, MinimumCovarianceDeterminantReweighting, MinimumCovarianceDeterminant, …"
```

# MCD covariance

```@docs
AbstractRobustReweighting
MinimumCovarianceDeterminantReweighting
MinimumCovarianceDeterminant
PortfolioOptimisers.mcd_fit
PortfolioOptimisers.mcd_intensity
PortfolioOptimisers.mcd_reweight
StatsAPI.fit(ce::MinimumCovarianceDeterminant, X::MatNum; dims::Int = 1, mean = nothing, kwargs...)
```

## References

```@bibliography
Pages = [@__FILE__]
Canonical = false
```
