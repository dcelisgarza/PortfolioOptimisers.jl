```@meta
Description = "Covariance (a), private API of PortfolioOptimisers.jl: show_fields, densify, robust_cov, robust_cor, compat_cov, compat_cor, library_covariance_estimator, …"
```

# Covariance (a): private API

The weights of a portfolio and the covariance matrix of its assets give the portfolio variance, which the classic Markowitz portfolio [markowitz1952](@cite) uses as its measure of risk. The entries below support the two sample estimators of the covariance and the correlation, [`GeneralCovariance`](@ref) and [`Covariance`](@ref).

## General covariance

[`GeneralCovariance`](@ref) calls a `StatsBase` covariance estimator through the functions below. They retry a call without the keywords that the estimator does not take, and they make a lazy observation matrix dense before a weighted call.

```@docs
show_fields(::GeneralCovariance)
densify
robust_cov
robust_cor
compat_cov
compat_cor
library_covariance_estimator
weighted_correlation_guard
```

## Covariance

```@docs
show_fields(::Covariance)
covariance_centre_and_estimator
covariance_inner_estimator
```

## Available-case fit

With a [`CoveragePolicy`](@ref) in its `cvg` field, the estimator computes the covariance of each pair of assets from the rows that the pair shares, where both returns are finite and both assets are active. Without a policy, it computes the ordinary sample covariance over the assets that have no gap in the window. [`PortfolioOptimisers.coverage_covariance`](@ref) selects one of the two fits from the type of the `cvg` field.

```@docs
PortfolioOptimisers.coverage_covariance
PortfolioOptimisers.coverage_covariance(f, ce::Covariance{<:Any, <:Any, <:FullMoment}, ::Nothing, X::MatNum)
PortfolioOptimisers.coverage_covariance(f, ce::Covariance{<:Any, <:Any, <:FullMoment, Nothing}, cvg::CoveragePolicy, X::MatNum)
PortfolioOptimisers.coverage_covariance(f, ce::Covariance{<:Any, <:Any, <:SemiMoment}, ::Nothing, X::MatNum)
PortfolioOptimisers.coverage_covariance(f, ce::Covariance{<:Any, <:Any, <:SemiMoment, Nothing}, cvg::CoveragePolicy, X::MatNum)
PortfolioOptimisers.coverage_correlation
gap_fill_value(::Covariance{<:Any, <:Any, <:Any, <:Any, <:CoveragePolicy})
```

## References

```@bibliography
Pages = [@__FILE__]
Canonical = false
```
