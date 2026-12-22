```@meta
Description = "Covariance (a), public API of PortfolioOptimisers.jl: GeneralCovariance, Covariance, cov, cor, the sample covariance and correlation of a window."
```

# [Covariance (a)](@id api-covariance)

The covariance matrix measures how the returns of the assets vary together. The mean-variance portfolio of Markowitz [markowitz1952](@cite) takes the portfolio variance as its risk, which is `w' Σ w` for the weights `w` and the covariance matrix `Σ`. This page has the sample covariance and correlation estimators.

## General covariance

```@docs
GeneralCovariance
cov(ce::GeneralCovariance, X::MatNum; dims::Int = 1, mean = nothing, kwargs...)
cor(ce::GeneralCovariance, X::MatNum; dims::Int = 1, mean = nothing, kwargs...)
```

## Covariance

```@docs
Covariance
cov(ce::Covariance, X::MatNum; dims::Int = 1, mean = nothing, kwargs...)
cor(ce::Covariance, X::MatNum; dims::Int = 1, mean = nothing, kwargs...)
```

## References

```@bibliography
Pages = [@__FILE__]
Canonical = false
```
