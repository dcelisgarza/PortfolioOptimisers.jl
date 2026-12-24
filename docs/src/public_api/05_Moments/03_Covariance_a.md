```@meta
Description = "Covariance (a), public API of PortfolioOptimisers.jl: GeneralCovariance, factory, cov, cor, covariance_fit_weights, assert_covariance_rows, Covariance."
```

# [Covariance (a)](@id api-covariance)

The covariance matrix measures how the returns of the assets vary together. The mean-variance portfolio of Markowitz [markowitz1952](@cite) takes the portfolio variance as its risk, which is `w' Σ w` for the weights `w` and the covariance matrix `Σ`. This page has the sample covariance and correlation estimators.

## General covariance

```@docs
GeneralCovariance
factory(ce::StatsBase.CovarianceEstimator, args...; kwargs...)
cov(ce::GeneralCovariance, X::MatNum; dims::Int = 1, mean = nothing, kwargs...)
cor(ce::GeneralCovariance, X::MatNum; dims::Int = 1, mean = nothing, kwargs...)
```

An estimator of another package can read one kind of observation weights only, and it can need a number of observations. The first function below gives it the weights in the form that it reads. The second one refuses a sample that is too small for it. Load CovarianceEstimation.jl, and the extension of the library adds the methods for its estimators.

```@docs
PortfolioOptimisers.covariance_fit_weights
PortfolioOptimisers.assert_covariance_rows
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
