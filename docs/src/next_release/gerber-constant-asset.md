```@meta
Description = "The Gerber covariance estimators now give a constant asset, such as cash, a variance of exactly zero, and three calls that read the old variance change."
```

# [The Gerber variance of a constant asset](@id migration-next-gerber-constant-asset)

[`GerberCovariance`](@ref), [`GerberIQCovariance`](@ref) and [`SmythBrobyCovariance`](@ref) now give a constant asset, such as cash, a variance of exactly zero, as [`Covariance`](@ref) does. Before, the variance was `4.9e-32`, the square of `eps`. The correlation from `cor` keeps its values: 1 with the asset itself and 0 with each other asset.

**Three calls change for a constant asset.**

- An [`EntropyPoolingPrior`](@ref) or a [`MeucciEntropyPoolingPrior`](@ref) over one of these estimators throws a `DomainError` for a correlation, a skewness or a kurtosis view that names a constant asset. None of the three is defined there. Before, the prior accepted a correlation view such as `(A, CASH) == 0.3`. Remove the constant asset from the view.
- A correlation view that takes its target from the prior correlation of a constant asset, such as `(A, B) == prior(A, CASH)`, throws an `ArgumentError`. That prior correlation is now `NaN`. Before, it was 0. Write the number in the view: `(A, B) == 0.0`.
- [`distance`](@ref) of the covariance matrix alone gives `NaN` in the row of a constant asset, and a clustering of those distances refuses the asset. Give the estimator and the returns in place of the matrix:

```julia
#! Before, this gave a finite row for a constant asset. Now the row is NaN.
distance(Distance(), cov(GerberCovariance(), X))
#! This gives a finite row, before and now.
distance(Distance(), GerberCovariance(), X)
```
