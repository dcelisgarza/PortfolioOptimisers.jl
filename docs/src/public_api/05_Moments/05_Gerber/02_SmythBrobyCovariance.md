```@meta
Description = "Smyth-Broby Covariance, public API of PortfolioOptimisers.jl: AbstractBaseSmythBrobyCovariance, SmythBroby0, SmythBroby1, SmythBroby2, SmythBrobyGerber0, …"
```

# Smyth-Broby Covariance

```@docs
AbstractBaseSmythBrobyCovariance
SmythBroby0
SmythBroby1
SmythBroby2
SmythBrobyGerber0
SmythBrobyGerber1
SmythBrobyGerber2
SmythBrobyCount0
SmythBrobyCount1
SmythBrobyCount2
SmythBrobyCovariance
cov(ce::SmythBrobyCovariance, X::MatNum; dims::Int = 1, kwargs...)
cor(ce::SmythBrobyCovariance, X::MatNum; dims::Int = 1, kwargs...)
```

## References

```@bibliography
Pages = [@__FILE__]
Canonical = false
```
