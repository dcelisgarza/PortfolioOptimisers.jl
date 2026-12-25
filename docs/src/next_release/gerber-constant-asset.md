```@meta
Description = "The Gerber covariance estimators now give a constant asset, such as cash, a variance of exactly zero, and two calls that read the old variance now raise."
```

# [The Gerber variance of a constant asset](@id migration-next-gerber-constant-asset)

[`GerberCovariance`](@ref), [`GerberIQCovariance`](@ref) and [`SmythBrobyCovariance`](@ref) now give a constant asset, such as cash, a variance of exactly zero, as [`Covariance`](@ref) does. Before, the variance was `4.9e-32`, the square of `eps`. The correlation from `cor` keeps its values: 1 with the asset itself and 0 with each other asset.

**Two calls now raise an error.**

- An [`EntropyPoolingPrior`](@ref) or a [`MeucciEntropyPoolingPrior`](@ref) over one of these estimators throws a `DomainError` for a correlation, a skewness or a kurtosis view that names a constant asset. None of the three is defined there. Before, the prior accepted the view, and its row held for almost every target. Remove the asset from the view.
- [`distance`](@ref) of the covariance matrix alone gives `NaN` in the row of a constant asset, and a clustering of those distances refuses the asset. Give the estimator and the returns in place of the matrix:

```julia
#! Before, this gave a finite row for a constant asset. Now the row is NaN.
distance(Distance(), cov(GerberCovariance(), X))
#! This gives a finite row, before and now.
distance(Distance(), GerberCovariance(), X)
```

**Some numbers move when the returns hold a constant asset.** A [`PortfolioOptimisersCovariance`](@ref) that denoises, detones or repairs the covariance matrix now leaves the asset out of that step. The other assets then get the result of a sample without it.
