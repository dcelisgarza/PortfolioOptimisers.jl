```@meta
Description = "Covariance (a), public API of PortfolioOptimisers.jl: GeneralCovariance, cov, cor, covariance_fit_weights, Covariance."
```

# [Covariance (a)](@id api-covariance)

The covariance matrix measures how the returns of the assets vary together. The mean-variance portfolio of Markowitz [markowitz1952](@cite) takes the portfolio variance as its risk, which is `w' Σ w` for the weights `w` and the covariance matrix `Σ`. This page has the sample covariance and correlation estimators.

## General covariance

```@docs
GeneralCovariance
cov(ce::GeneralCovariance, X::MatNum; dims::Int = 1, mean = nothing, kwargs...)
cor(ce::GeneralCovariance, X::MatNum; dims::Int = 1, mean = nothing, kwargs...)
```

An estimator of another package can read one kind of observation weights only. The function below gives it the weights in that form. Load CovarianceEstimation.jl, and the extension of the library adds the methods for its estimators.

```@docs
PortfolioOptimisers.covariance_fit_weights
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
